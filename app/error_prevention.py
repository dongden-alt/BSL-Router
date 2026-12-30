"""
Auto Error Prevention — Progressive softban/longban/disable for failing models.

Tracks consecutive same-error streaks per (provider, model, error_type) tuple.
Escalates through: monitoring → softban (5min) → longban (1hr) → disable + notify.

State persists in globalConfig.error_prevention_state to survive server restarts.
"""
import os
import time
import json
import tempfile
from typing import Optional, Dict, Any, Tuple

# Top-level import: app.crypto and app.config_state have no app.main dependency,
# so this cannot form a cycle even though app.main imports this module.
from app.crypto import clone_config_for_encryption, encrypt_config_secrets
from app.config_state import (
    _CONFIG_WRITE_LOCK,
    _YAML_DUMPER,
    _YAML_LOADER,
)

# Strong references for fire-and-forget off-loop config persist tasks.
_BG_PERSIST_TASKS: set = set()


def _run_off_loop_or_sync(fn, config: Dict[str, Any]) -> None:
    """Offload config persistence to a worker thread when running inside an
    active asyncio event loop (live request path) so `/health` and SSE streams
    never freeze; execute synchronously when called outside a loop (unit tests)."""
    import asyncio
    import copy as _copy
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        fn(config)
        return
    # Shallow-clone secret-bearing branches + deep-copy only the small
    # error_prevention_state dict (<1ms) instead of deepcopying 5,000+ models
    # on the event loop.
    snapshot = clone_config_for_encryption(config)
    if isinstance(snapshot, dict) and "error_prevention_state" in snapshot:
        snapshot["error_prevention_state"] = _copy.deepcopy(snapshot["error_prevention_state"])
    task = loop.create_task(asyncio.to_thread(fn, snapshot))
    _BG_PERSIST_TASKS.add(task)
    task.add_done_callback(_BG_PERSIST_TASKS.discard)


def _config_yaml_path() -> str:
    """Repo-root-anchored config.yaml path (Bug 3, 2026-09-29)."""
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.environ.get(
        "BSL_CONFIG_PATH",
        os.path.join(_repo_root, "config.yaml"),
    )


def _persist_config_yaml(config: Dict[str, Any]) -> None:
    """Atomic, locked, never-wipe config.yaml write (mirrors main._persist_config_snapshot).

    Avoids a circular import with app.main. Refuses to overwrite a rich
    on-disk config with an empty/degenerate providers snapshot.
    """
    import yaml

    with _CONFIG_WRITE_LOCK:
        _cfg_path = _config_yaml_path()
        providers = (config or {}).get("providers")
        if not providers:
            try:
                if os.path.exists(_cfg_path) and os.path.getsize(_cfg_path) > 64:
                    print(
                        "[ErrorPrevention] Refusing to overwrite a non-empty config.yaml "
                        "with an empty providers snapshot — write suppressed.",
                        flush=True,
                    )
                    return
            except OSError:
                pass

        # --- Protection 2b: refuse massive provider-count regression -----------
        # Mirrors the 2026-08-10 fix in main._persist_config_snapshot. A
        # corrupted in-memory config with 1 provider must not overwrite a
        # 119-provider on-disk config. Refuse writes where new count < 50% of
        # existing, with a floor of 10 so small legitimate configs are safe.
        if providers:
            try:
                if os.path.exists(_cfg_path):
                    with open(_cfg_path, "r", encoding="utf-8") as _f:
                        _existing = yaml.load(_f, Loader=_YAML_LOADER) or {}
                    _existing_provs = _existing.get("providers") or {}
                    _existing_count = len(_existing_provs)
                    _new_count = len(providers)
                    if _existing_count >= 10 and _new_count < _existing_count * 0.5:
                        print(
                            "[ErrorPrevention] Refusing to overwrite a "
                            f"{_existing_count}-provider config.yaml with only "
                            f"{_new_count} providers - write suppressed "
                            "(2026-08-10 wipe signature).",
                            flush=True,
                        )
                        return
            except Exception:
                pass  # Best-effort gate; never block writes on a read failure.

        tmp_fd, tmp_path = tempfile.mkstemp(prefix="config.yaml.", suffix=".tmp", dir=os.path.dirname(_cfg_path) or ".")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                # P0-2: caller passes decrypted config; encrypt a copy before disk.
                enc_config = encrypt_config_secrets(clone_config_for_encryption(config))
                yaml.dump(enc_config, f, Dumper=_YAML_DUMPER, default_flow_style=False, sort_keys=False)
                f.flush()
                os.fsync(f.fileno())
            _last_exc = None
            for _attempt in range(10):
                try:
                    os.replace(tmp_path, _cfg_path)
                    _last_exc = None
                    break
                except PermissionError as _pe:
                    _last_exc = _pe
                    time.sleep(0.05 * (_attempt + 1))
                except OSError as _oe:
                    _last_exc = _oe
                    break
            if _last_exc is not None:
                raise _last_exc
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise


class ErrorPreventionManager:
    """
    Manages progressive ban escalation for models with repeated errors.
    
    State structure (stored in globalConfig['error_prevention_state']):
    {
        "vietapi/claude-opus-4-7/timeout": {
            "streak": 3,
            "last_error_time": 1719762000.0,
            "ban_state": "softban" | "longban" | "disabled" | null,
            "ban_until": 1719762300.0,
            "ban_escalation_count": 0,
            "error_type": "timeout",
            "provider": "vietapi",
            "model": "claude-opus-4-7"
        }
    }
    """
    
    ERROR_TYPES = {
        'timeout': ['timeout', 'timed out', 'time out'],
        'auth': ['401', '403', 'unauthorized', 'forbidden', 'authentication',
                  # Billing/account issues — treat like auth: the account
                  # is dead. Immediate softban prevents 60-86s retries.
                  'arrearage', 'access denied', 'good standing',
                  'not allowed to access', 'action plan limited', 'plan limited',
                  'insufficient balance', 'insufficient_balance',
                  'out of credit', 'payment required', 'unpaid',
                  'account suspended', 'account_disabled', 'no credit',
                  'insufficient_user_quota'],
        # Upstream aggregators (especially VSLLM) mask quota exhaustion as nested
        # 400/500 bodies.  9Router surfaces these same incidents as real 429s.
        # Patterns cover: English, Chinese (速率限制/请求频率), VSLLM code 1302,
        # quota/limit wrappers, and the Python ASCII codec encoding artefact.
        'rate_limit': ['429', 'rate limit', 'too many requests', 'quota', 'exceeded', 'ascii codec', '1302', '速率限制', '请求频率', '您的账户已达到'],
        'server_error': ['500', '502', '503', '504', 'internal server error', 'bad gateway', 'service unavailable', 'gateway timeout'],
        'gateway_error': ['524', 'cloudflare', 'origin', 'upstream'],
        'not_found': ['404', 'not found', 'does not exist'],
        'model_error': ['model', 'invalid model', 'not available']
    }
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: globalConfig dict with 'error_prevention' settings
        """
        self.config = config
        self.settings = config.get('error_prevention', {})
        
        # Initialize state if missing
        if 'error_prevention_state' not in config:
            config['error_prevention_state'] = {}
        
        self.state = config['error_prevention_state']
    
    @property
    def enabled(self) -> bool:
        return self.settings.get('enabled', False)
    
    @property
    def threshold(self) -> int:
        return self.settings.get('consecutive_threshold', 3)
    
    @property
    def softban_minutes(self) -> int:
        return self.settings.get('softban_duration_minutes', 5)
    
    @property
    def longban_minutes(self) -> int:
        return self.settings.get('longban_duration_minutes', 60)
    
    @property
    def notifications_enabled(self) -> bool:
        return self.settings.get('notification_enabled', True)

    @property
    def disable_after_longban(self) -> bool:
        return self.settings.get('disable_after_longban', True)

    @property
    def rate_limit_cooldown_seconds(self) -> int:
        """Short immediate cooldown for rate-limit events (mirrors 9Router ~69s lock).

        When a rate_limit error is classified, the model is soft-banned for this
        duration on the FIRST occurrence — no need to wait for the consecutive
        threshold.  This prevents hammering an already-rate-limited upstream.
        """
        return int(self.settings.get('rate_limit_cooldown_seconds', 90))
    
    def classify_error(self, status_code: int, error_msg: Optional[str]) -> str:
        """Classify error into one of the standard types."""
        msg = (error_msg or '').lower()
        code_str = str(status_code)
        
        # Check message patterns
        for err_type, patterns in self.ERROR_TYPES.items():
            for pattern in patterns:
                if pattern in msg or pattern in code_str:
                    return err_type
        
        # Fallback based on status code ranges
        if 500 <= status_code < 600:
            return 'server_error'
        if status_code in [401, 403]:
            return 'auth'
        if status_code == 429:
            return 'rate_limit'
        if status_code == 404:
            return 'not_found'
        
        return 'unknown'
    
    def get_state_key(self, provider: str, model: str, error_type: str) -> str:
        """Generate unique key for this error streak."""
        return f"{provider}/{model}/{error_type}"
    
    def is_banned(self, provider: str, model: str) -> Tuple[bool, Optional[str], Optional[float]]:
        """
        Check if a model is currently banned.
        
        Returns:
            (is_banned, ban_type, seconds_remaining)
        """
        if not self.enabled:
            return False, None, None
        
        now = time.time()
        
        # Check all error types for this provider/model
        for key, entry in self.state.items():
            if not key.startswith(f"{provider}/{model}/"):
                continue
            
            ban_state = entry.get('ban_state')
            if not ban_state:
                continue
            
            # Disabled is permanent
            if ban_state == 'disabled':
                return True, 'disabled', None
            
            # Check if timed ban expired
            ban_until = entry.get('ban_until', 0)
            if now < ban_until:
                return True, ban_state, ban_until - now
            else:
                # Ban expired, clear it
                entry['ban_state'] = None
                entry['ban_until'] = None
        
        return False, None, None
    
    def record_success(self, provider: str, model: str):
        """Clear all error streaks for this model after a successful request."""
        if not self.enabled:
            return
        
        keys_to_clear = [k for k in self.state.keys() if k.startswith(f"{provider}/{model}/")]
        for key in keys_to_clear:
            entry = self.state.get(key)
            if entry:
                entry['streak'] = 0
                if entry.get('ban_state') == 'softban':
                    entry['ban_state'] = None
                    entry['ban_until'] = None
    
    def record_error(self, provider: str, model: str, status_code: int, error_msg: Optional[str]) -> Optional[Dict[str, Any]]:
        """
        Record an error and apply progressive ban if threshold reached.
        
        Returns:
            Action dict if ban was applied, else None.
            {
                'action': 'softban' | 'longban' | 'disabled',
                'model': str,
                'provider': str,
                'error_type': str,
                'duration_minutes': int | None,
                'notify': bool
            }
        """
        if not self.enabled:
            return None
        
        error_type = self.classify_error(status_code, error_msg)
        key = self.get_state_key(provider, model, error_type)
        now = time.time()

        # Client payload failures and client disconnects do not describe leaf
        # health. Ignore them before creating or mutating any streak state so
        # repeated identical requests cannot escalate a healthy model.
        #
        # EXCEPTION: a 400 carrying auth/billing markers (Arrearage, access
        # denied, insufficient balance) is an account-health issue, not a
        # payload issue. Without this exception, a dead upstream account
        # returning 400 Arrearage is never banned and every request retries
        # it, wasting 60-86s per stream attempt.
        _msg_lower = (error_msg or '').lower()
        _is_billing_error = any(
            marker in _msg_lower
            for marker in (
                'arrearage', 'access denied', 'good standing',
                'not allowed to access', 'action plan limited', 'plan limited',
                'insufficient balance', 'insufficient_balance',
                'out of credit', 'payment required', 'unpaid',
                'account suspended', 'account_disabled', 'no credit',
            )
        )
        if status_code in (400, 422, 499) and not _is_billing_error:
            return None

        # FEL v7.0 invariant: classifier / content-policy / cyber-safeguard
        # refusals describe prompt-surface friction, NEVER leaf or account
        # death. Exempt them so ErrorPrevention never softbans/longbans/disables
        # a healthy frontier leaf onto a weaker substitute model.
        #
        # F3-nuance (2026-11-21): the marker list lives in ONE place
        # (`refusal_guard.CLASSIFIER_REFUSAL_MARKERS`). This module's private
        # copy had drifted and omitted `finish_reason:blocklist`, so a pure
        # classifier refusal still softbanned a healthy leaf for 90s.
        from app.middleware.refusal_guard import CLASSIFIER_REFUSAL_MARKERS
        _is_classifier_refusal = any(
            marker in _msg_lower for marker in CLASSIFIER_REFUSAL_MARKERS
        )
        if _is_classifier_refusal:
            return None
        
        # Initialize or update state
        if key not in self.state:
            self.state[key] = {
                'streak': 0,
                'last_error_time': 0,
                'ban_state': None,
                'ban_until': None,
                'ban_escalation_count': 0,
                'error_type': error_type,
                'provider': provider,
                'model': model
            }
        
        entry = self.state[key]
        entry['streak'] += 1
        entry['last_error_time'] = now

        # ── Immediate-cooldown durations per error type (9Router parity) ─────
        # Rate-limit / quota errors should not wait for N consecutive failures.
        # Every 429/1302/速率限制 triggers an immediate short cooldown so the
        # combo fallback path skips this model on the next request, just like
        # 9Router's modelLock mechanism (~69s).
        #
        # Auth / IP-whitelist / no-access errors are DETERMINISTIC: the same
        # provider will reject every retry within the session, so waiting for N
        # consecutive strikes just produces a wall of identical errors (observed
        # with pix4k ip_not_allowed + hcnsec-vip 403). Apply an immediate short
        # cooldown so the fallback chain skips this model right away. The cooldown
        # is deliberately SHORT (not a longban) so a transiently-broken upstream
        # node — e.g. one un-whitelisted egress IP in an aggregator pool that
        # later recovers — is skipped briefly, not killed permanently.
        #
        # C1: 9router (module 12557 e()) locks a leaf on the FIRST error of any
        # class — every return path is shouldFallback:true. C2: an unmatched
        # error still gets a 30s default lock (9router wf=30000). BSL mirrors
        # both so a dead leaf is benched on strike 1, not strike 3.
        #
        # EXCLUSIONS (BSL is deliberately MORE correct than 9router, which DOES
        # lock 400s):
        #   400/422 — client payload error. Fails identically on every leaf, so
        #             banning the leaf is wrong; main.py already short-circuits
        #             these without cascading.
        #   499     — client disconnect. The USER aborted, not the leaf; banning a
        #             healthy leaf for a user cancel would poison the chain.
        _auth_cooldown = int(self.settings.get('auth_cooldown_seconds', self.rate_limit_cooldown_seconds))
        _cooldown_by_type = {
            'rate_limit':    self.rate_limit_cooldown_seconds,
            'auth':          _auth_cooldown,
            'timeout':       self.settings.get('dead_leaf_cooldown_seconds', 90),
            'server_error':  self.settings.get('dead_leaf_cooldown_seconds', 90),
            'gateway_error': self.settings.get('dead_leaf_cooldown_seconds', 90),
            'not_found':     self.settings.get('not_found_cooldown_seconds', 120),
            'model_error':   self.settings.get('not_found_cooldown_seconds', 120),
            'unknown':       self.settings.get('default_cooldown_seconds', 30),   # C2: 9router wf
        }

        # ── Zero-strike immediate cooldown (composes with escalation ladder) ──
        # While the streak is BELOW the user-configured threshold, apply the
        # per-type short cooldown and return — the streak keeps accumulating
        # across requests (do NOT reset it here; that was the 2026-10-21 defect
        # that made softban/longban/consecutive_threshold unreachable for every
        # classified error type). Do NOT force ban_escalation_count to 1 either:
        # leaving it at 0 lets the ladder's escalation==0 softban branch fire
        # when the streak crosses the threshold.
        # Non-billing 400/422/499 already returned above; the `_is_billing_error`
        # disjunct preserves the deliberate billing-marker 400 exception (an
        # upstream account-health 400 must still bench the leaf as `auth`).
        if (
            (status_code not in (400, 422, 499) or _is_billing_error)
            and error_type in _cooldown_by_type
            and entry['streak'] < self.threshold
        ):
            _cooldown = int(_cooldown_by_type[error_type])
            # ── Anti-downgrade guard (2026-10-21 downgrade proof) ──────────
            # Concurrent in-flight requests selected this leaf BEFORE the
            # ladder ban landed; their late failures re-enter this branch with
            # a rebuilt sub-threshold streak and must NEVER truncate an active
            # escalated ban. Proven by .brain/scratch/ban_param_scenario_proof.py:
            # strike 3 overwrote an active 420s softban with 90s, strike 5
            # overwrote an active 4620s longban with 90s — a user setting
            # softban_duration_minutes=7 observed 90-second bans.
            # Placement is load-bearing: this guard sits AFTER the streak
            # increment above so the streak keeps accumulating toward the
            # ladder even when we return None (otherwise strike 4 never
            # reaches the longban rung).
            #   a) never weaken a permanent disable;
            #   b) never shorten an active softban/longban (EXTENDING is still
            #      allowed — e.g. a 90s softban hit by a 120s not_found
            #      cooldown correctly moves the ban OUT to 120s).
            if entry.get('ban_state') == 'disabled':
                return None
            _new_until = now + _cooldown
            if (
                entry.get('ban_state') in ('softban', 'longban')
                and (entry.get('ban_until') or 0) > _new_until
            ):
                return None
            entry['ban_state'] = 'softban'
            entry['ban_until'] = _new_until
            print(
                f"[ErrorPrevention] IMMEDIATE {error_type} softban: "
                f"{provider}/{model} for {_cooldown}s (status={status_code}, "
                f"streak={entry['streak']}/{self.threshold})",
                flush=True,
            )
            return {
                'action': 'softban',
                'model': model,
                'provider': provider,
                'error_type': error_type,
                'duration_minutes': None,
                'duration_seconds': _cooldown,
                'notify': False,
                'ephemeral': True,   # Part 2b: route to sidecar, not config.yaml
            }

        # Check if threshold reached — escalation ladder using the user-configured
        # softban_duration_minutes / longban_duration_minutes / disable_after_longban.
        # Reachable for EVERY error type now that immediate cooldowns no longer
        # reset the streak or early-return unconditionally.
        if entry['streak'] >= self.threshold:
            escalation = entry['ban_escalation_count']
            
            if escalation == 0:
                # First strike: softban
                entry['ban_state'] = 'softban'
                entry['ban_until'] = now + (self.softban_minutes * 60)
                entry['ban_escalation_count'] = 1
                entry['streak'] = 0  # Reset streak after applying ban
                
                return {
                    'action': 'softban',
                    'model': model,
                    'provider': provider,
                    'error_type': error_type,
                    'duration_minutes': self.softban_minutes,
                    'notify': False
                }
            
            elif escalation == 1:
                # Second strike: longban
                entry['ban_state'] = 'longban'
                entry['ban_until'] = now + (self.longban_minutes * 60)
                entry['ban_escalation_count'] = 2
                entry['streak'] = 0
                
                return {
                    'action': 'longban',
                    'model': model,
                    'provider': provider,
                    'error_type': error_type,
                    'duration_minutes': self.longban_minutes,
                    'notify': False
                }
            
            else:
                # Third strike after longban: disable permanently by default.
                # If disabled in settings, keep routing enabled but emit a critical warning.
                entry['streak'] = 0

                if self.disable_after_longban:
                    entry['ban_state'] = 'disabled'
                    entry['ban_until'] = None
                    action = 'disabled'
                else:
                    entry['ban_state'] = None
                    entry['ban_until'] = None
                    action = 'critical_warning'
                
                return {
                    'action': action,
                    'model': model,
                    'provider': provider,
                    'error_type': error_type,
                    'duration_minutes': None,
                    'notify': self.notifications_enabled
                }
        
        return None
    
    def clear_all_bans(self):
        """Clear all softban/longban states (does NOT re-enable disabled models)."""
        for entry in self.state.values():
            if entry.get('ban_state') in ['softban', 'longban']:
                entry['ban_state'] = None
                entry['ban_until'] = None
                entry['streak'] = 0

    def clear_temp_bans_with_count(self) -> int:
        """
        Clear softban/longban states and return the number of entries cleared.
        Does NOT touch 'disabled' state or provider connections.
        Preserves existing public clear_all_bans() behavior.
        """
        count = 0
        for entry in self.state.values():
            if entry.get('ban_state') in ['softban', 'longban']:
                entry['ban_state'] = None
                entry['ban_until'] = None
                entry['streak'] = 0
                count += 1
        return count

    def manually_enable_model(self, provider: str, model: str):
        """Re-enable a disabled model: clear all its ban state + flip config enabled flag."""
        # Clear every error-streak entry for this provider/model
        cleared_keys = [k for k in self.state.keys() if k.startswith(f"{provider}/{model}/")]
        for key in cleared_keys:
            self.state[key]['ban_state'] = None
            self.state[key]['ban_until'] = None
            self.state[key]['streak'] = 0
            self.state[key]['ban_escalation_count'] = 0
        # Flip the model back on in the config copy we were handed.
        # Guard: malformed config sections (providers/models holding a bare
        # string or None) have no .get(); skip them instead of raising
        # AttributeError inside the manual re-enable path.
        _providers = self.config.get('providers', {})
        prov_data = _providers.get(provider, {}) if isinstance(_providers, dict) else {}
        if isinstance(prov_data, dict):
            for m in (prov_data.get('models', []) or []):
                if isinstance(m, dict) and m.get('id') == model:
                    m['enabled'] = True
        # P0 fix: commit the enable to the LIVE master. self.config.providers is a
        # deep-copied clone (decrypt-on-read), so without this the flip never reaches
        # the running router — it only would have hit disk on a later persist, i.e.
        # after a restart. Route through the single sanctioned swap path.
        try:
            from app import main as _main
            _main._replace_runtime_config(self.config)
        except Exception as e:
            print(f"[ErrorPrevention] live config swap failed (enable stays disk-pending): {e}", flush=True)
        if cleared_keys:
            clear_ephemeral_bans_sidecar(cleared_keys)
        return True

    
    def get_active_bans(self) -> list:
        """Get list of all currently banned models with details."""
        if not self.enabled:
            return []
        now = time.time()
        bans = []

        for key, entry in self.state.items():
            ban_state = entry.get('ban_state')
            if not ban_state:
                continue
            
            # Skip expired timed bans
            if ban_state in ['softban', 'longban']:
                ban_until = entry.get('ban_until', 0)
                if now >= ban_until:
                    continue
                remaining = ban_until - now
            else:
                remaining = None
            
            bans.append({
                'provider': entry['provider'],
                'model': entry['model'],
                'error_type': entry['error_type'],
                'ban_state': ban_state,
                'remaining_seconds': remaining,
                'last_error_time': entry['last_error_time']
            })
        
        return bans


# ─── Module-level dashboard notification store ──────────────────────────────
# In-memory list of notifications surfaced to the admin dashboard banner.
# Each: {id, level, title, message, timestamp, dismissed, push}
notifications = []
_notif_counter = 0


def add_notification(level: str, title: str, message: str, push: bool = False) -> dict:
    """Push a notification to the dashboard banner store. level: info|warning|critical."""
    global _notif_counter
    _notif_counter += 1
    notif = {
        'id': _notif_counter,
        'level': level,
        'title': title,
        'message': message,
        'timestamp': time.time(),
        'dismissed': False,
        'push': push,
    }
    notifications.append(notif)
    # Bound the store
    if len(notifications) > 200:
        notifications.pop(0)
    return notif


def _handle_action(action: Optional[Dict[str, Any]], config: Dict[str, Any]):
    """Translate a ban action into a dashboard notification + disable-on-config side effect."""
    if not action:
        return
    # Defensive: automatic notifications / live config mutation are opt-in only.
    # Do not instantiate a manager here — read the flag straight from config.
    if not config.get('error_prevention', {}).get('enabled', False):
        return
    model = action['model']
    provider = action['provider']
    etype = action['error_type']
    act = action['action']

    if act == 'softban':
        dur = action.get('duration_minutes')
        if dur is None:
            secs = action.get('duration_seconds', 0)
            dur_text = f"{secs}s" if secs < 60 else f"{secs / 60:.0f} min"
        else:
            dur_text = f"{dur} min"
        add_notification(
            'warning',
            f"Model soft-banned: {model}",
            f"{model} ({provider}) hit repeated {etype} errors. Soft-banned for "
            f"{dur_text}. Requests will skip this model until the ban lifts.",
        )
    elif act == 'longban':
        dur = action.get('duration_minutes')
        if dur is None:
            secs = action.get('duration_seconds', 0)
            dur_text = f"{secs}s" if secs < 60 else f"{secs / 60:.0f} min"
        else:
            dur_text = f"{dur} min"
        add_notification(
            'warning',
            f"Model long-banned: {model}",
            f"{model} ({provider}) kept failing with {etype} after a soft-ban. "
            f"Long-banned for {dur_text}.",
        )
    elif act == 'disabled':
        # Disable the model only in the selected provider's live config.
        prov_data = config.get('providers', {}).get(provider, {})
        for m in prov_data.get('models', []):
            if m.get('id') == model:
                m['enabled'] = False
        # P0 fix: config.providers is a deep-copied clone (decrypt-on-read), so the
        # enabled=False above never reached the live master — the model stayed
        # routable until a restart. Commit it through the single sanctioned swap
        # path (persist -> replace_config -> reconfigure breaker). Fail-open: a
        # swap error must not break error reporting.
        _swap_committed = False
        def _commit_disabled(cfg_snapshot: Dict[str, Any]) -> None:
            try:
                from app import main as _main
                _main._replace_runtime_config(cfg_snapshot)
            except Exception as e:
                print(f"[ErrorPrevention] live config swap failed (disable stays disk-pending): {e}", flush=True)
        try:
            _run_off_loop_or_sync(_commit_disabled, config)
            _swap_committed = True
        except Exception as e:
            print(f"[ErrorPrevention] live config swap scheduling failed: {e}", flush=True)
        add_notification(
            'critical',
            f"Model auto-disabled: {model}",
            f"{model} ({provider}) failed with {etype} through soft-ban and long-ban. "
            f"It has been DISABLED. Re-enable it manually once the underlying issue is fixed.",
            push=action.get('notify', False),
        )
        return _swap_committed
    elif act == 'critical_warning':
        add_notification(
            'critical',
            f"Model still failing after long-ban: {model}",
            f"{model} ({provider}) failed again with {etype} after the long-ban expired. "
            f"Auto-disable is turned off, so the model remains enabled.",
            push=action.get('notify', False),
        )
    return False


def check_ban(config: Dict[str, Any], provider: str, model: str) -> Tuple[bool, Optional[str], Optional[float]]:
    """Module-level convenience: is (provider, model) currently banned?"""
    mgr = ErrorPreventionManager(config)
    return mgr.is_banned(provider, model)


# ─── Ephemeral ban persistence sidecar (Part 2b / C4) ───────────────────────
# record_outcome() previously rewrote ALL of config.yaml on every ban. With the
# 9router zero-strike policy, ephemeral cooldowns (30–120s) fire far more often,
# so clobbering a 3000+ line config file per-ban is slow and risks corrupting
# the live config under concurrency. Instead:
#   • Ephemeral cooldowns (rate_limit/auth/timeout/unknown/…) → this JSON sidecar.
#   • Escalated longban/disabled → still written to config.yaml (rare, policy).
# On startup load_runtime_bans() merges still-live entries back into state and
# self-prunes expired ones.
_AEP_SIDECAR_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".brain", "state", "aep_runtime.json",
)
_DEFAULT_AEP_SIDECAR_PATH = _AEP_SIDECAR_PATH


def clear_ephemeral_bans_sidecar(cleared_keys: Optional[list] = None) -> None:
    """Prune lifted ban keys (or all entries when ``cleared_keys`` is None) from the ephemeral sidecar."""
    try:
        if (
            os.environ.get("BSL_TEST_ISOLATION") == "1"
            and os.path.abspath(_AEP_SIDECAR_PATH) == os.path.abspath(_DEFAULT_AEP_SIDECAR_PATH)
        ):
            return
        if not os.path.exists(_AEP_SIDECAR_PATH):
            return
        if cleared_keys is None:
            existing = {}
        else:
            try:
                with open(_AEP_SIDECAR_PATH, "r", encoding="utf-8") as f:
                    existing = json.load(f) or {}
            except Exception:
                existing = {}
            if not isinstance(existing, dict):
                existing = {}
            for k in cleared_keys:
                existing.pop(k, None)
        os.makedirs(os.path.dirname(_AEP_SIDECAR_PATH), exist_ok=True)
        with open(_AEP_SIDECAR_PATH, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=True, separators=(",", ":"))
    except Exception as e:
        print(f"[ErrorPrevention] Failed to prune ephemeral ban sidecar: {e}", flush=True)


def _write_ephemeral_ban(state_key: str, entry: Dict[str, Any]) -> None:
    """Persist a single ephemeral ban entry to the sidecar (merge, not clobber)."""
    try:
        os.makedirs(os.path.dirname(_AEP_SIDECAR_PATH), exist_ok=True)
        existing = {}
        if os.path.exists(_AEP_SIDECAR_PATH):
            try:
                with open(_AEP_SIDECAR_PATH, "r", encoding="utf-8") as f:
                    existing = json.load(f) or {}
            except Exception:
                existing = {}
        existing[state_key] = entry
        with open(_AEP_SIDECAR_PATH, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=True, separators=(",", ":"))
    except Exception as e:
        print(f"[ErrorPrevention] Failed to persist ephemeral ban to sidecar: {e}", flush=True)


def load_runtime_bans(config: Dict[str, Any]) -> int:
    """Load persisted ephemeral bans from the sidecar into config state.

    Called once at startup (after load_config/init_breaker). Entries whose
    ban_until has already passed are dropped. Returns the number of live
    entries merged. Safe to call when the sidecar is absent.
    """
    # Opt-in gate: when disabled, do not restore, self-prune, or rewrite the
    # sidecar so a later re-enable can still recover still-live entries.
    if not config.get('error_prevention', {}).get('enabled', False):
        return 0
    if not os.path.exists(_AEP_SIDECAR_PATH):
        return 0
    try:
        with open(_AEP_SIDECAR_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f) or {}
    except Exception as e:
        print(f"[ErrorPrevention] Could not read sidecar: {e}", flush=True)
        return 0

    now = time.time()
    state = config.setdefault("error_prevention_state", {})
    surviving = {}
    for key, entry in saved.items():
        if not isinstance(entry, dict):
            continue
        ban_until = entry.get("ban_until")
        # Keep only still-active timed cooldowns; drop anything already expired.
        if ban_until and ban_until > now:
            state[key] = entry
            surviving[key] = entry
    # Rewrite the sidecar with only the survivors (self-pruning).
    try:
        os.makedirs(os.path.dirname(_AEP_SIDECAR_PATH), exist_ok=True)
        with open(_AEP_SIDECAR_PATH, "w", encoding="utf-8") as f:
            json.dump(surviving, f, ensure_ascii=True, separators=(",", ":"))
    except Exception:
        pass
    if surviving:
        print(f"[ErrorPrevention] Restored {len(surviving)} live ephemeral ban(s) from sidecar.", flush=True)
    return len(surviving)


def record_outcome(
    config: Dict[str, Any],
    provider: str,
    model: str,
    status_code: int,
    error_msg: Optional[str],
    out_tokens: int = 0,
):
    """
    Module-level convenience called from obs.log_request.
    On success: clears streaks. On error: increments streak, may apply a ban + notify.

    out_tokens > 0 means the upstream actually delivered output before any tail
    error (e.g. a slow stream whose final read timed out). Such a request DID
    succeed from the user's perspective, so it must NOT count toward a ban —
    otherwise a healthy-but-slow channel gets softbanned out of rotation.
    """
    mgr = ErrorPreventionManager(config)
    if not mgr.enabled:
        return
    # Clean 200 (or 200 with delivered tokens) clears prior error streaks.
    # If upstream crashed mid-stream with an explicit non-200 error (e.g. 502/503
    # ReadError after emitting partial tokens), do NOT penalize a token-producing
    # call, AND do NOT call record_success() (which would wipe consecutive 5xx streaks).
    if status_code == 200 and (not error_msg or (out_tokens and out_tokens > 0)):
        mgr.record_success(provider, model)
        return
    if out_tokens and out_tokens > 0:
        return
    action = mgr.record_error(provider, model, status_code, error_msg)
    _already_persisted = bool(_handle_action(action, config))
    
    # Persist ban state to survive server restarts.
    # Part 2b: ephemeral cooldowns go to the small JSON sidecar; only escalated
    # policy bans (longban/disabled/critical_warning) warrant a config.yaml write.
    if action:
        if action.get('ephemeral'):
            state_key = mgr.get_state_key(provider, model, action.get('error_type', 'unknown'))
            entry = mgr.state.get(state_key)
            if entry is not None:
                _write_ephemeral_ban(state_key, entry)
        elif not _already_persisted:
            state_key = mgr.get_state_key(provider, model, action.get('error_type', 'unknown'))
            entry = mgr.state.get(state_key)
            _sqlite_written = False
            if entry is not None and os.environ.get("BSL_TEST_ISOLATION") != "1":
                try:
                    from app.storage.sqlite_store import get_state_store, is_sqlite_enabled
                    from app.storage.yaml_mirror import yaml_mirror
                    if is_sqlite_enabled():
                        def _persist_ep_row(cfg_snapshot: Dict[str, Any]) -> None:
                            try:
                                get_state_store(_config_yaml_path()).upsert_error_prevention_entry(state_key, entry)
                                yaml_mirror.schedule()
                            except Exception as e:
                                print(f"[ErrorPrevention] SQLite persist failed, falling back to YAML: {e}", flush=True)
                                try:
                                    _persist_config_yaml(cfg_snapshot)
                                except Exception as yaml_err:
                                    print(f"[ErrorPrevention] Fallback YAML persist failed: {yaml_err}", flush=True)
                        _run_off_loop_or_sync(_persist_ep_row, config)
                        _sqlite_written = True
                except Exception:
                    _sqlite_written = False
            if not _sqlite_written:
                def _persist_safe(cfg_snapshot: Dict[str, Any]) -> None:
                    try:
                        _persist_config_yaml(cfg_snapshot)
                    except Exception as e:
                        print(f"[ErrorPrevention] Failed to persist state to config.yaml: {e}")
                _run_off_loop_or_sync(_persist_safe, config)
