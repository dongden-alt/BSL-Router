"""
Connection-Level Circuit Breaker — Per-account health isolation.

Complements the existing model-level ErrorPrevention system. ErrorPrevention
bans at the (provider, model) granularity; this module tracks health at the
finer (provider, model, connection_index) granularity so that one bad API key
or rate-limited account does not poison the entire provider+model pool.

States (per connection key):
  CLOSED    — healthy, traffic flows normally
  OPEN      — unhealthy, connection skipped during selection
  HALF_OPEN — recovery probe in-flight; one request allowed to test

Taxonomy (non-penalizing events NEVER increment failure count):
  - client_disconnected: user aborted (tab close, IDE exit) — not an upstream fault
  - client_error (400/413/422): oversized prompt, malformed body — caller's fault
  - success (HTTP 200 + out_tokens > 0): resets failure count
  - upstream errors (5xx, timeout, network): increment failure count
  - rate_limit (429): immediate OPEN (like ErrorPrevention's cooldown)
  - stream_stall: 200 connected but no data within stream_stall_timeout — increment
    (wired via _stall_watchdog wrapper in main.py, catches hung accounts that
    accept connections but never send body data)

All operations are fail-open: any exception in the breaker itself must never
break the proxy path. The breaker is an optimization, not a gate.
"""
import re
import time
from datetime import datetime, timezone
from typing import Dict, Any, Optional, Tuple, List

# ── Dim-triggering error types ────────────────────────────────────────────
# A key flagged with one of these is "dimmed" in the admin UI: the whole row
# goes muted because the account itself is unusable (drained/rate-limited or
# auth-dead), not because of a transient server fault. The dim persists until
# the FIRST of: (a) a successful probe/request returns the state to CLOSED,
# (b) the admin toggles the key off→on (reset_connection), or (c) router
# restart (all breaker state is in-memory by design).
DIM_ERROR_TYPES = ("rate_limit", "auth")

# ── Non-penalizing error markers ────────────────────────────────────────────
# These error strings in stats["error"] must NEVER count toward breaker
# failure counts. They represent client-side behavior, not upstream faults.
NON_PENALIZING_MARKERS = (
    "client_disconnected",
)

# ── Error classification ────────────────────────────────────────────────
# Genuine rate-limit / quota-exhaustion signals ONLY. These trip the
# connection immediately (an account-level health problem). Deliberately
# EXCLUDES bare "exceeded" (which matches client "context length exceeded")
# and "ascii codec" (an encoding fault, not a rate limit) — both of those
# are client-side faults handled by CLIENT_ERROR_MARKERS below. In a
# connection breaker an immediate OPEN is unforgiving, so a caller sending
# an oversized prompt must never isolate a healthy account.
RATE_LIMIT_MARKERS = (
    "429", "rate limit", "rate_limit", "too many requests",
    "quota", "1302",
    "usage_limit_reached", "limit_reached", "insufficient_quota",
    "credit balance", "out of credits", "plan_limit", "monthly_limit",
    "weekly_limit", "daily_limit", "quota_exceeded",
    "\u901f\u5ea6\u9650\u5236", "\u8bf7\u6c42\u9891\u7387",
)

# Client-side request faults (oversized prompt, malformed body, bad params).
# These are the CALLER's problem, not connection health — they must NEVER
# increment the failure count. Kept distinct from client_disconnected only
# for clearer telemetry; both are treated as non-penalizing downstream.
CLIENT_ERROR_MARKERS = (
    "context length", "context_length", "maximum context",
    "token limit", "max_tokens", "too many tokens",
    "too long", "request too large", "payload too large",
    "string too long", "invalid_request_error", "ascii codec",
)

AUTH_MARKERS = (
    "401", "403", "unauthorized", "forbidden", "authentication",
    # Billing/account issues — the account is dead, not the request.
    # Without these, a 400 Arrearage falls through to client_error
    # (non-penalizing) and the same dead connection is retried on every
    # request, wasting 60-86s per stream attempt before failing.
    "arrearage", "access denied", "account is in good standing",
    "insufficient balance", "insufficient_balance", "out of credit",
    "payment required", "billing", "unpaid", "account suspended",
    "account_disabled", "no credit",
    "invalid_grant", "token_expired", "re-authorize",
    "account_deactivated", "account_suspended", "organization_disabled",
)

SERVER_ERROR_MARKERS = (
    "500", "502", "503", "504", "internal server error",
    "bad gateway", "service unavailable", "gateway timeout",
    "524", "cloudflare",
)

TUNNEL_DOWN_STATUS_CODES = frozenset({521, 522, 523, 525, 526, 530})

TUNNEL_DOWN_MARKERS = (
    "cloudflare tunnel error",
    "argo tunnel error",
    "error 1033",
    "error 1016",
    "origin dns error",
    "web server is down",
    "origin is unreachable",
)

TIMEOUT_MARKERS = (
    "timeout", "timed out", "time out",
)


def _classify_for_breaker(status_code: int, error_msg: Optional[str]) -> str:
    """Classify an outcome for breaker accounting.

    Returns one of: 'success', 'non_penalizing', 'client_error',
    'rate_limit', 'auth', 'tunnel_down', 'server_error', 'timeout',
    'network', 'unknown_error'.

    Precedence (highest first):
      1. Hard status codes — 429->rate_limit, 401/402/403->auth
      2. client_disconnected — non-penalizing
      2a. Cloudflare Tunnel / origin-down (521/522/523/525/526/530, Error 1033/1016)
      3. Token-rate co-occurrence — rate signal + token/quota/request words
      4. Generic rate-limit and auth text markers
      5. Client-error markers — oversized prompt, malformed body (non-penalizing)
      6. Timeout / server-error text markers
      7. Status-code fallback — 5xx, 400/413/422, network(0), success(200)
    """
    msg = (error_msg or "").lower()

    # 1. Hard status-code gates — outrank fuzzy message matching.
    #    A 429 is NEVER client-fixable; 401/403 are NEVER caused by prompt size.
    if status_code == 429:
        return "rate_limit"
    if status_code in (401, 402, 403):
        return "auth"
    if status_code == 404 and "requested entity was not found" in msg:
        return "auth"

    # 2. Non-penalizing: client disconnects are never the upstream's fault.
    if status_code == 499:
        return "non_penalizing"
    for marker in NON_PENALIZING_MARKERS:
        if marker in msg:
            return "non_penalizing"

    # 2a. Origin / Cloudflare Tunnel outage (e.g. HTTP 530 / Error 1033):
    #     the origin cloudflared daemon or host is offline, so waiting 3 strikes
    #     only burns duplicate roundtrips before failing over.
    if status_code in TUNNEL_DOWN_STATUS_CODES:
        return "tunnel_down"
    for marker in TUNNEL_DOWN_MARKERS:
        if marker in msg:
            return "tunnel_down"

    # 2b. Stream stall: upstream accepted connection (200) but sent no data
    #     within the stall timeout. Classified as server_error — the
    #     connection is unhealthy, not the request.
    if "stream_stall" in msg:
        return "server_error"

    # 3. Token-rate-limit co-occurrence guard. Handles in-band proxy errors
    #    where status is unreliable (200/0) but the message carries a genuine
    #    rate/quota signal. Must fire BEFORE client_error so TPM limits are
    #    not swallowed by "too many tokens" / "token limit" markers.
    _has_rate_signal = (
        "rate limit" in msg or "rate_limit" in msg
        or "per minute" in msg or "per-minute" in msg
        or "tpm" in msg or "rpm" in msg
    )
    _has_quota_subject = "token" in msg or "quota" in msg or "request" in msg
    if _has_rate_signal and _has_quota_subject:
        return "rate_limit"

    for marker in RATE_LIMIT_MARKERS:
        if marker in msg:
            return "rate_limit"
    for marker in AUTH_MARKERS:
        if marker in msg:
            return "auth"

    for marker in CLIENT_ERROR_MARKERS:
        if marker in msg:
            return "client_error"

    # 7. Timeout.
    for marker in TIMEOUT_MARKERS:
        if marker in msg:
            return "timeout"

    # 8. Server errors.
    for marker in SERVER_ERROR_MARKERS:
        if marker in msg or marker in str(status_code):
            return "server_error"

    # 9. Status-code fallback (text markers exhausted).
    if 500 <= status_code < 600:
        return "server_error"
    if status_code in (400, 413, 422):
        return "client_error"

    # Network-level (no status code, connection refused / DNS / etc.)
    if status_code == 0 and msg:
        return "network"

    if status_code == 200 and not error_msg:
        return "success"

    return "unknown_error"


TERMINAL_ACCOUNT_BAN_MARKERS = (
    "violation of terms of service",
    "terms of service",
    "disabled in this account",
    "this service has been disabled",
    "account_disabled",
    "account disabled",
    "account has been disabled",
    "account_suspended",
    "account suspended",
    "account_deactivated",
    "access_suspended",
    "organization_disabled",
    "validation_required",
    "verify your account",
    "appeal_url",
    "token_revoked",
    "oauth_token_revoked",
    "user_banned",
)


def is_terminal_account_ban(status_code: int, error_msg: Optional[str]) -> bool:
    """Return True when an upstream error indicates a terminal account/ToS ban."""
    if status_code not in (400, 401, 403) and not error_msg:
        return False
    msg = (error_msg or "").lower()
    return any(marker in msg for marker in TERMINAL_ACCOUNT_BAN_MARKERS)


class CircuitBreaker:
    """
    Manages per-connection circuit breaker state.

    State key: "{provider}/{model}/{connection_index}"

    State structure (in-memory, NOT persisted — connection health is
    ephemeral and should re-probe on restart):
    {
        "state": "CLOSED" | "OPEN" | "HALF_OPEN",
        "consecutive_failures": int,
        "last_failure_time": float,
        "opened_at": float,
        "open_until": float,       # CLOSED when in HALF_OPEN probe
        "last_success_time": float,
        "total_failures": int,
        "total_successes": int,
        "last_error_type": str,
    }
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.state: Dict[str, Dict[str, Any]] = {}
        # Dimmed keys: key="{provider}/{conn_index}" → epoch seconds when the
        # dim started. Deliberately SEPARATE from self.state so it survives
        # nothing except process lifetime — restart clears it (requirement).
        self.dim: Dict[str, float] = {}
        # Last selection per key: key="{provider}/{conn_index}" →
        # {"ts": epoch, "model": model_id}. Powers the admin UI's "which key
        # is serving right now" indicator. In-memory, lost on restart.
        self.last_used: Dict[str, Dict[str, Any]] = {}
        # Connection-wide terminal ban quarantine: key="{provider}/{conn_index}" →
        # {"open_until": epoch, "reason": str, "status_code": int, "since": epoch}.
        # Ensures a ToS-banned account is skipped across ALL models, not just one.
        self.banned_connections: Dict[str, Dict[str, Any]] = {}
        # Deduplicated in-flight out-of-band tunnel health probes (key -> Task).
        self._inflight_tunnel_probes: Dict[str, Any] = {}
        # Optional async probe override `(base_url) -> (alive: bool, detail: str)` for hermetic tests.
        self._tunnel_probe_fn: Any = None

    @property
    def settings(self) -> Dict[str, Any]:
        """Live view of the circuit_breaker section.

        Deliberately NOT cached at construction. This used to be
        `self.settings = config.get("circuit_breaker", {})`, which froze the
        sub-dict at startup: saving new breaker settings from the admin panel
        (POST /api/config) rebuilt the top-level config, but the breaker kept
        reading the sub-dict captured on the original one. Toggling `enabled`
        or changing a threshold appeared to save (it did persist to
        config.yaml) yet had no effect until a full restart.
        """
        return self.config.get("circuit_breaker", {}) or {}

    def reconfigure(self, config: Dict[str, Any]) -> None:
        """Point the breaker at a replacement config dict.

        Accumulated per-connection health in self.state is PRESERVED on
        purpose: editing an unrelated config field must not silently clear
        every OPEN connection and re-admit traffic to accounts already known
        to be failing.
        """
        self.config = config

    @property
    def enabled(self) -> bool:
        return self.settings.get("enabled", True)

    @property
    def failure_threshold(self) -> int:
        """Consecutive failures before OPEN."""
        return int(self.settings.get("failure_threshold", 3))

    @property
    def recovery_timeout(self) -> int:
        """Seconds in OPEN before transitioning to HALF_OPEN for a probe."""
        return int(self.settings.get("recovery_timeout", 30))

    @property
    def max_recovery_timeout(self) -> int:
        """Upper bound (seconds) for exponential HALF_OPEN re-open backoff."""
        base = self.recovery_timeout
        if base <= 0:
            return 0
        return max(base, int(self.settings.get("max_recovery_timeout", 300)))

    @property
    def tunnel_down_cooldown(self) -> int:
        """Initial OPEN cooldown (seconds) for dead Cloudflare/origin tunnels (530/1033)."""
        if "tunnel_down_cooldown_seconds" in self.settings:
            return int(self.settings.get("tunnel_down_cooldown_seconds", 60))
        base = self.recovery_timeout
        if base <= 0:
            return 0
        return max(base, 60)

    def _compute_reopen_cooldown(self, base_cooldown: float, half_open_failures: int) -> float:
        if base_cooldown <= 0:
            return 0.0
        if half_open_failures <= 0:
            return float(base_cooldown)
        cap = max(float(base_cooldown), float(self.max_recovery_timeout))
        return min(float(base_cooldown) * (2 ** min(int(half_open_failures), 4)), cap)

    @property
    def stream_stall_timeout(self) -> int:
        """Seconds without TTFT before a stream is declared stalled."""
        return int(self.settings.get("stream_stall_timeout", 30))

    def _key(self, provider: str, model: str, conn_index: int) -> str:
        return f"{provider}/{model}/{conn_index}"

    @staticmethod
    def _dim_key(provider: str, conn_index: int) -> str:
        return f"{provider}/{conn_index}"

    def _get_or_init(self, key: str) -> Dict[str, Any]:
        if key not in self.state:
            self.state[key] = {
                "state": "CLOSED",
                "consecutive_failures": 0,
                "half_open_failures": 0,
                "last_failure_time": 0.0,
                "opened_at": 0.0,
                "open_until": 0.0,
                "last_success_time": 0.0,
                "total_failures": 0,
                "total_successes": 0,
                "last_error_type": None,
            }
        return self.state[key]

    def is_open(
        self, provider: str, model: str, conn_index: int
    ) -> Tuple[bool, Optional[float]]:
        """Check if a connection is currently OPEN (skip during selection).

        Returns:
            (is_open, seconds_remaining)
            — is_open=True means the connection should be SKIPPED.
            — HALF_OPEN returns (False, None) so the probe request can flow.
        """
        if not self.enabled:
            return False, None

        now = time.time()
        ban_info = self.banned_connections.get(self._dim_key(provider, conn_index))
        if isinstance(ban_info, dict):
            ban_until = float(ban_info.get("open_until", 0.0) or 0.0)
            if now < ban_until:
                return True, ban_until - now
            self.banned_connections.pop(self._dim_key(provider, conn_index), None)

        key = self._key(provider, model, conn_index)
        entry = self.state.get(key)
        if entry is None:
            return False, None

        current = entry.get("state", "CLOSED")

        if current == "OPEN":
            open_until = entry.get("open_until", 0.0)
            if now >= open_until:
                # Transition OPEN → HALF_OPEN: allow one probe request.
                entry["state"] = "HALF_OPEN"
                return False, None
            return True, open_until - now

        # CLOSED or HALF_OPEN: traffic flows.
        return False, None

    def _is_conn_banned(self, provider: str, idx: int, conn: Any) -> bool:
        if self._dim_key(provider, idx) in self.banned_connections:
            return True
        if isinstance(conn, dict):
            pd = conn.get("provider_data")
            if isinstance(pd, dict) and (pd.get("tos_banned") is True or pd.get("quarantined") is True):
                return True
        return False

    def filter_healthy_connections(
        self,
        provider: str,
        model: str,
        connections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Filter out OPEN and banned/quarantined connections from the selection pool.

        If ALL non-banned connections are OPEN, returns only the non-banned list
        (least-recently-failed first) so the proxy avoids deadlock on transient
        failures while NEVER re-admitting ToS-banned or quarantined accounts.
        """
        if not connections:
            return connections

        non_banned = [
            entry
            for entry in connections
            if not self._is_conn_banned(provider, entry["index"], entry["conn"])
        ]
        if not self.enabled or not non_banned:
            return non_banned

        healthy = []
        for entry in non_banned:
            idx = entry["index"]
            is_open, remaining = self.is_open(provider, model, idx)
            if not is_open:
                healthy.append(entry)

        if healthy:
            return healthy

        def _sort_key(entry):
            idx = entry["index"]
            key = self._key(provider, model, idx)
            s = self.state.get(key, {})
            return s.get("last_failure_time", 0.0)

        print(
            f"[CircuitBreaker] All {len(non_banned)} non-banned connections OPEN for "
            f"{provider}/{model} — falling back to least-recently-failed "
            f"(avoiding deadlock, excluding banned/quarantined)",
            flush=True,
        )
        return sorted(non_banned, key=_sort_key)

    def are_all_eligible_connections_open(
        self,
        config: Optional[Dict[str, Any]],
        provider: str,
        model: str,
    ) -> Tuple[bool, Optional[float]]:
        """Return (True, min_remaining_s) when EVERY eligible enabled connection
        for (provider, model) is currently OPEN or quarantined.

        Used by combo resolution (`resolve_combo` / `advance_combo_retry`) so a
        multi-provider combo skips a single-key (or all-keys-open) dead leaf
        during its OPEN cooldown instead of falling into intra-provider deadlock
        avoidance and hammering an offline Cloudflare tunnel on every turn.
        Calling `is_open()` here also naturally transitions expired OPEN keys to
        `HALF_OPEN` (`returns False`), automatically re-admitting a single probe
        once the cooldown expires. Fail-open on missing/malformed config.
        """
        if not self.enabled:
            return False, None
        try:
            if not isinstance(config, dict):
                return False, None
            cb_cfg = config.get("circuit_breaker")
            if isinstance(cb_cfg, dict) and cb_cfg.get("enabled") is False:
                return False, None
            providers = config.get("providers")
            if not isinstance(providers, dict):
                return False, None
            prov_cfg = providers.get(provider)
            if not isinstance(prov_cfg, dict):
                return False, None
            connections = prov_cfg.get("connections")
            if not isinstance(connections, list) or not connections:
                return False, None

            enabled = [
                (i, c)
                for i, c in enumerate(connections)
                if isinstance(c, dict) and c.get("enabled", True)
            ]
            if not enabled:
                return False, None

            allowed_indexes = None
            models_list = prov_cfg.get("models")
            if isinstance(models_list, list):
                for m in models_list:
                    if isinstance(m, dict) and (m.get("id") == model or m.get("name") == model):
                        raw_idxs = m.get("connection_indexes")
                        if (
                            isinstance(raw_idxs, list)
                            and raw_idxs
                            and all(isinstance(x, int) for x in raw_idxs)
                        ):
                            allowed_indexes = set(raw_idxs)
                        break

            eligible = (
                [(i, c) for i, c in enabled if i in allowed_indexes]
                if allowed_indexes is not None
                else enabled
            )
            if not eligible:
                return False, None

            min_remaining: Optional[float] = None
            now = time.time()
            for idx, conn in eligible:
                if self._is_conn_banned(provider, idx, conn):
                    ban_info = self.banned_connections.get(self._dim_key(provider, idx)) or {}
                    rem = max(0.0, float(ban_info.get("open_until", 0.0) or 0.0) - now)
                    min_remaining = rem if min_remaining is None else min(min_remaining, rem)
                    continue
                key = self._key(provider, model, idx)
                entry = self.state.get(key)
                base_url = str((conn or {}).get("base_url") or "").strip()
                if (
                    isinstance(entry, dict)
                    and entry.get("state") == "OPEN"
                    and entry.get("last_error_type") == "tunnel_down"
                    and now >= float(entry.get("open_until", 0.0) or 0.0)
                    and base_url.startswith(("http://", "https://"))
                ):
                    bg_rem = self._try_schedule_background_tunnel_probe(key, entry, base_url, now)
                    if bg_rem is not None:
                        min_remaining = bg_rem if min_remaining is None else min(min_remaining, bg_rem)
                        continue
                open_flag, rem = self.is_open(provider, model, idx)
                if not open_flag:
                    return False, None
                if rem is not None:
                    min_remaining = rem if min_remaining is None else min(min_remaining, rem)
            return True, min_remaining
        except Exception:
            return False, None

    async def _default_tunnel_http_probe(self, base_url: str) -> Tuple[bool, str]:
        """Lightweight 0-token origin reachability probe (`GET {base_url}/v1/models`).

        Returns `(True, status_label)` as soon as Cloudflare reaches a live origin
        (`status < 500`, including `200`, `401`, `403`, `404`), and `(False, reason)`
        while the tunnel/origin remains offline (`530`, `521-526`, `5xx`, or network error).
        """
        import httpx
        probe_url = base_url.rstrip("/") + "/v1/models"
        try:
            async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
                resp = await client.get(probe_url, headers={"User-Agent": "BSL-Router-HealthProbe/1.0"})
                sc = int(resp.status_code)
                if sc in TUNNEL_DOWN_STATUS_CODES or sc >= 500:
                    return False, f"status={sc}"
                body_head = (resp.text or "")[:300].lower()
                if any(m in body_head for m in TUNNEL_DOWN_MARKERS):
                    return False, f"status={sc}:tunnel_marker"
                return True, f"status={sc}"
        except Exception as exc:
            return False, type(exc).__name__

    def _try_schedule_background_tunnel_probe(
        self,
        key: str,
        entry: Dict[str, Any],
        base_url: str,
        now: float,
    ) -> Optional[float]:
        """When an OPEN `tunnel_down` cooldown expires inside an active asyncio loop,
        keep the breaker OPEN for foreground combo traffic (zero `[530]` console spam
        and zero wasted TTFT on user turns) while verifying origin recovery out-of-band.
        Returns the extended cooldown seconds if scheduled, or None when no loop is running.
        """
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        next_failures = int(entry.get("half_open_failures", 0)) + 1
        next_cd = self._compute_reopen_cooldown(float(self.tunnel_down_cooldown), next_failures)
        if next_cd <= 0:
            return None
        entry["open_until"] = max(float(entry.get("open_until", 0.0) or 0.0), now + next_cd)

        existing = self._inflight_tunnel_probes.get(key)
        if existing is not None and not existing.done():
            return max(0.0, float(entry["open_until"]) - now)

        probe_fn = self._tunnel_probe_fn or self._default_tunnel_http_probe

        async def _runner() -> None:
            try:
                alive, detail = await probe_fn(base_url)
                ts = time.time()
                cur = self.state.get(key)
                if not isinstance(cur, dict):
                    return
                if alive:
                    cur["state"] = "CLOSED"
                    cur["consecutive_failures"] = 0
                    cur["half_open_failures"] = 0
                    cur["open_until"] = 0.0
                    print(
                        f"[CircuitBreaker] Background tunnel probe RECOVERED ({detail}) "
                        f"for {key} -> CLOSED",
                        flush=True,
                    )
                else:
                    cur["half_open_failures"] = next_failures
                    cur["state"] = "OPEN"
                    cur["opened_at"] = ts
                    cur["open_until"] = max(float(cur.get("open_until", 0.0) or 0.0), ts + next_cd)
                    print(
                        f"[CircuitBreaker] Background tunnel probe still DOWN ({detail}) "
                        f"for {key} — keeping OPEN for {next_cd:.0f}s",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[CircuitBreaker] Background tunnel probe error (non-blocking): {exc}", flush=True)
            finally:
                self._inflight_tunnel_probes.pop(key, None)

        task = loop.create_task(_runner())
        self._inflight_tunnel_probes[key] = task
        return next_cd

    def record_outcome(
        self,
        provider: str,
        model: str,
        conn_index: int,
        status_code: int,
        error_msg: Optional[str] = None,
        out_tokens: int = 0,
    ):
        """Record a request outcome and update breaker state.

        Call AFTER the request completes (or fails). Fail-open: any internal
        exception is swallowed to protect the proxy path.

        Classification rules:
        - success (200, no error, OR out_tokens > 0): reset to CLOSED
        - non_penalizing (client_disconnected): no change (neutral)
        - client_error (400/413/422, oversized prompt): no change (neutral)
        - rate_limit: immediate OPEN
        - other errors: increment; OPEN if threshold reached
        """
        # DIM LIFECYCLE (audit G5): this early-return means the dim can only
        # be SET while the breaker is enabled. Displaying an already-set dim
        # in the admin UI does NOT require the breaker (status_extras reports
        # dimmed regardless), so a dim set just before the user disables the
        # breaker stays visible until cleared by: a successful request
        # through the key, an admin toggle off→on (reset_connection), or a
        # router restart.
        if not self.enabled:
            return

        try:
            classification = _classify_for_breaker(status_code, error_msg)

            # Non-penalizing: don't touch the breaker. Both a client abort
            # and a client-side request fault leave connection health intact.
            if classification in ("non_penalizing", "client_error"):
                return

            key = self._key(provider, model, conn_index)
            entry = self._get_or_init(key)
            prev_state = entry.get("state", "CLOSED")
            now = time.time()

            # Success (or partial success with tokens): reset to CLOSED.
            if classification == "success":
                entry["state"] = "CLOSED"
                entry["consecutive_failures"] = 0
                entry["half_open_failures"] = 0
                entry["last_success_time"] = now
                entry["total_successes"] += 1
                # A live success un-dims the key: the account demonstrably
                # works again (requirement: dim clears on whatever comes first).
                self.dim.pop(self._dim_key(provider, conn_index), None)
                self.banned_connections.pop(self._dim_key(provider, conn_index), None)
                # If this was a HALF_OPEN probe and it succeeded, the CLOSED
                # transition above already handles recovery.
                return

            # Origin / Cloudflare Tunnel down (e.g. HTTP 530 / Error 1033):
            # Immediate OPEN on strike 1 (with bounded exponential backoff on
            # failed HALF_OPEN probes) without dimming the API key as auth/quota.
            if classification == "tunnel_down":
                entry["consecutive_failures"] += 1
                entry["total_failures"] += 1
                entry["last_failure_time"] = now
                entry["last_error_type"] = classification
                if prev_state == "HALF_OPEN":
                    entry["half_open_failures"] = int(entry.get("half_open_failures", 0)) + 1
                _cooldown = self._compute_reopen_cooldown(
                    float(self.tunnel_down_cooldown),
                    int(entry.get("half_open_failures", 0)),
                )
                entry["state"] = "OPEN"
                entry["opened_at"] = now
                entry["open_until"] = max(float(entry.get("open_until", 0.0) or 0.0), now + _cooldown)
                _verb = "RE-OPEN" if prev_state == "HALF_OPEN" else "OPEN"
                print(
                    f"[CircuitBreaker] {_verb} (tunnel_down, status={status_code}) {key} for "
                    f"{_cooldown:.0f}s",
                    flush=True,
                )
                return

            # Rate limit OR auth: immediate OPEN (account is dead/unusable).
            # Auth errors (401/403/Arrearage/billing) are deterministic — the
            # same account will reject every retry. Immediate OPEN prevents
            # threshold-1 wasted requests waiting 60-86s on a dead account.
            if classification in ("rate_limit", "auth"):
                entry["consecutive_failures"] += 1
                entry["total_failures"] += 1
                entry["last_failure_time"] = now
                entry["last_error_type"] = classification
                if prev_state == "HALF_OPEN":
                    entry["half_open_failures"] = int(entry.get("half_open_failures", 0)) + 1
                entry["state"] = "OPEN"
                entry["opened_at"] = now
                _cooldown = self._compute_reopen_cooldown(
                    float(self.recovery_timeout),
                    int(entry.get("half_open_failures", 0)),
                )
                _explicit_reset = False
                if classification == "rate_limit" and error_msg:
                    _m_sec = re.search(
                        r'"(?:resets_in_seconds|reset_after_seconds)"\s*:\s*(\d+(?:\.\d+)?)',
                        str(error_msg),
                    )
                    if _m_sec:
                        try:
                            _s = float(_m_sec.group(1))
                            if _s > _cooldown:
                                _cooldown = min(_s, 18000.0)
                                _explicit_reset = True
                        except Exception:
                            pass
                    else:
                        _m_ts = re.search(
                            r'"(?:resets_at|reset_at)"\s*:\s*(\d{10,}(?:\.\d+)?)',
                            str(error_msg),
                        )
                        if _m_ts:
                            try:
                                _s = float(_m_ts.group(1)) - now
                                if _s > _cooldown:
                                    _cooldown = min(_s, 18000.0)
                                    _explicit_reset = True
                            except Exception:
                                pass
                        else:
                            _m_hms = re.search(
                                r"resets\s+in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?",
                                str(error_msg),
                                re.IGNORECASE,
                            )
                            if _m_hms and any(_m_hms.groups()):
                                try:
                                    _h = float(_m_hms.group(1) or 0)
                                    _m = float(_m_hms.group(2) or 0)
                                    _sec = float(_m_hms.group(3) or 0)
                                    _s = _h * 3600.0 + _m * 60.0 + _sec
                                    if _s > _cooldown:
                                        _cooldown = min(_s, 18000.0)
                                        _explicit_reset = True
                                except Exception:
                                    pass
                    if not _explicit_reset:
                        _low_rl = str(error_msg).lower()
                        if "free allowance" in _low_rl and any(
                            _tok in _low_rl
                            for _tok in ("rolling", "7-day", "comes back", "period's free allowance", "used up")
                        ):
                            _cooldown = max(_cooldown, 1800.0)
                elif classification == "auth" and status_code == 404:
                    _cooldown = max(_cooldown, 3600.0)
                elif classification == "auth" and status_code == 403 and error_msg:
                    _low_auth = str(error_msg).lower()
                    if "free_models_disabled" in _low_auth or "confirm free-model data sharing" in _low_auth:
                        _cooldown = max(_cooldown, 1800.0)
                if is_terminal_account_ban(status_code, error_msg):
                    _cooldown = max(_cooldown, 86400.0)
                    self.banned_connections[self._dim_key(provider, conn_index)] = {
                        "open_until": now + _cooldown,
                        "since": now,
                        "status_code": status_code,
                        "reason": str(error_msg or "")[:300],
                    }
                elif str(provider or "").lower() in ("antigravity", "gemini-cli") and status_code == 403:
                    _cooldown = max(_cooldown, 86400.0)
                    self.banned_connections[self._dim_key(provider, conn_index)] = {
                        "open_until": now + _cooldown,
                        "since": now,
                        "status_code": 403,
                        "reason": str(error_msg or "google_403_quarantine")[:300] or "google_403_quarantine",
                    }
                entry["open_until"] = max(float(entry.get("open_until", 0.0) or 0.0), now + _cooldown)
                if classification == "rate_limit" and (
                    _explicit_reset or "usage_limit_reached" in str(error_msg or "").lower()
                ):
                    try:
                        from app import main as _bsl_main
                        _oq = getattr(_bsl_main, "_OAUTH_QUOTA", None)
                        if isinstance(_oq, dict):
                            _reset_sec = int(_cooldown)
                            _reset_iso = datetime.fromtimestamp(
                                now + _cooldown, tz=timezone.utc
                            ).isoformat()
                            _prov_q = _oq.setdefault(provider, {})
                            _existing_q = dict(_prov_q.get(conn_index) or {})
                            _existing_q["five_hour"] = {
                                "label": "5h",
                                "remaining_pct": 0.0,
                                "reset_in_seconds": _reset_sec,
                                "reset_at": _reset_iso,
                            }
                            _existing_q["captured_at"] = now
                            _prov_q[conn_index] = _existing_q
                    except Exception:
                        pass
                # Dim the key in the admin UI — the account is unusable, so
                # the whole row should read as "set aside" until recovered.
                self.dim.setdefault(self._dim_key(provider, conn_index), now)
                print(
                    f"[CircuitBreaker] OPEN ({classification}) {key} for "
                    f"{_cooldown:.0f}s",
                    flush=True,
                )
                return

            # Other failures: increment, maybe OPEN.
            entry["consecutive_failures"] += 1
            entry["total_failures"] += 1
            entry["last_failure_time"] = now
            entry["last_error_type"] = classification

            # HALF_OPEN probe failed: re-OPEN with bounded exponential backoff.
            if prev_state == "HALF_OPEN":
                entry["half_open_failures"] = int(entry.get("half_open_failures", 0)) + 1
                _reopen_cd = self._compute_reopen_cooldown(
                    float(self.recovery_timeout),
                    int(entry.get("half_open_failures", 0)),
                )
                entry["state"] = "OPEN"
                entry["opened_at"] = now
                entry["open_until"] = max(float(entry.get("open_until", 0.0) or 0.0), now + _reopen_cd)
                print(
                    f"[CircuitBreaker] RE-OPEN (HALF_OPEN probe failed, "
                    f"{classification}) {key} for {_reopen_cd:.0f}s",
                    flush=True,
                )
                return

            # CLOSED → OPEN when threshold reached.
            if (
                entry.get("state") == "CLOSED"
                and entry["consecutive_failures"] >= self.failure_threshold
            ):
                entry["state"] = "OPEN"
                entry["opened_at"] = now
                entry["open_until"] = now + self.recovery_timeout
                print(
                    f"[CircuitBreaker] OPEN ({entry['consecutive_failures']} "
                    f"consecutive {classification}) {key} for "
                    f"{self.recovery_timeout}s",
                    flush=True,
                )

        except Exception as e:
            # Fail-open: breaker must never break the proxy.
            print(f"[CircuitBreaker] record_outcome error (non-blocking): {e}", flush=True)

    def get_health_summary(self) -> List[Dict[str, Any]]:
        """Get health status of all tracked connections (for dashboard)."""
        now = time.time()
        summary = []
        for key, entry in self.state.items():
            parts = key.rsplit("/", 2)
            if len(parts) != 3:
                continue
            provider, model, conn_idx = parts
            current_state = entry.get("state", "CLOSED")

            # Refresh OPEN → HALF_OPEN if timeout expired.
            if current_state == "OPEN" and now >= entry.get("open_until", 0):
                current_state = "HALF_OPEN"

            remaining = None
            if current_state == "OPEN":
                remaining = max(0, entry.get("open_until", 0) - now)

            summary.append({
                "provider": provider,
                "model": model,
                "connection_index": int(conn_idx),
                "state": current_state,
                "consecutive_failures": entry.get("consecutive_failures", 0),
                "total_failures": entry.get("total_failures", 0),
                "total_successes": entry.get("total_successes", 0),
                "remaining_seconds": remaining,
                "last_error_type": entry.get("last_error_type"),
                "last_failure_time": entry.get("last_failure_time"),
                "last_success_time": entry.get("last_success_time"),
            })
        return summary

    def reset_all(self):
        """Reset all connections to CLOSED (admin action)."""
        for entry in self.state.values():
            entry["state"] = "CLOSED"
            entry["consecutive_failures"] = 0
            entry["half_open_failures"] = 0
            entry["open_until"] = 0.0
        self.dim.clear()
        self.banned_connections.clear()

    def reset_connection(self, provider: str, conn_index: int) -> None:
        """Forget every breaker entry + dim for one key (admin toggle off→on).

        The user explicitly re-armed the key, so accumulated failure state and
        the UI dim must not linger: the next request gets a clean slate. All
        (provider, model, *) state keys are removed because a connection can
        participate in many models.
        """
        try:
            idx = int(conn_index)
        except (TypeError, ValueError):
            return
        prefix = f"{provider}/"
        suffix = f"/{idx}"
        doomed = [
            k for k in self.state
            if k.startswith(prefix) and k.endswith(suffix)
        ]
        for k in doomed:
            del self.state[k]
        self.dim.pop(self._dim_key(provider, idx), None)
        self.last_used.pop(self._dim_key(provider, idx), None)
        self.banned_connections.pop(self._dim_key(provider, idx), None)

    def record_selection(
        self, provider: str, model: str, conn_index: int
    ) -> None:
        """Remember which key a request was dispatched on (active-key indicator).

        Called at selection time, before the upstream response arrives, so the
        indicator shows the key IN USE even for long streaming requests. The
        recorded timestamp doubles as "last used" once the request finishes.
        Fail-open: never raise into the proxy path.
        """
        try:
            self.last_used[self._dim_key(provider, int(conn_index))] = {
                "ts": time.time(),
                "model": model,
            }
        except Exception:
            pass

    def status_extras(self) -> Dict[str, Any]:
        """Dim + last-used payloads for /api/breaker/status (UI consumption)."""
        now = time.time()
        dim_entries = []
        for dk, since in self.dim.items():
            try:
                provider, idx = dk.rsplit("/", 1)
                dim_entries.append({
                    "provider": provider,
                    "conn_index": int(idx),
                    "since": round(float(since), 1),
                    "age_seconds": round(max(0.0, now - float(since)), 1),
                })
            except Exception:
                continue
        used_entries = []
        for dk, info in self.last_used.items():
            try:
                provider, idx = dk.rsplit("/", 1)
                ts = float(info.get("ts", 0.0))
                used_entries.append({
                    "provider": provider,
                    "conn_index": int(idx),
                    "ts": round(ts, 1),
                    "age_seconds": round(max(0.0, now - ts), 1),
                    "model": info.get("model"),
                })
            except Exception:
                continue
        banned_entries = []
        for dk, info in self.banned_connections.items():
            try:
                provider, idx = dk.rsplit("/", 1)
                open_until = float(info.get("open_until", 0.0) or 0.0)
                if now >= open_until:
                    continue
                banned_entries.append({
                    "provider": provider,
                    "conn_index": int(idx),
                    "remaining_seconds": round(max(0.0, open_until - now), 1),
                    "reason": info.get("reason", ""),
                })
            except Exception:
                continue
        return {"dimmed": dim_entries, "last_used": used_entries, "banned_connections": banned_entries}


# ── Module-level singleton ──────────────────────────────────────────────
# Instantiated once at import time and reconfigured when config reloads.
_breaker: Optional[CircuitBreaker] = None


def init_breaker(config: Dict[str, Any]) -> CircuitBreaker:
    """Initialize the global circuit breaker from config (fresh state).

    Called from load_config() at startup. Use reconfigure_breaker() instead
    when config changes at runtime, so health state survives the swap.
    """
    global _breaker
    _breaker = CircuitBreaker(config)
    return _breaker


def reconfigure_breaker(config: Dict[str, Any]) -> None:
    """Re-point the existing breaker at a replacement config dict.

    No-op when the breaker was never initialized. Fail-open: the breaker is
    an optimization, so a problem here must never break the proxy path.
    """
    try:
        if _breaker is not None:
            _breaker.reconfigure(config)
    except Exception as exc:  # pragma: no cover - defensive, fail-open
        print(f"[CircuitBreaker] reconfigure failed (non-blocking): {exc}", flush=True)


def get_breaker() -> Optional[CircuitBreaker]:
    """Get the global circuit breaker instance (or None if not initialized)."""
    return _breaker

