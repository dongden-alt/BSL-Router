"""Live OAuth & OneAPI billing quota probing service (Phase 3 Step 3.3).

Extracted verbatim from ``app/main.py`` with full monkeypatch compatibility via
``_hook()`` against ``app.main``.
"""
from __future__ import annotations

import asyncio
import base64 as _b64
import copy
from datetime import datetime, timezone
import json
import math
import re
import sys
import time
from typing import Any, Optional
from urllib.parse import quote as _url_quote

import httpx

from app import oauth_antiban as _oauth_antiban
from app.circuit_breaker import get_breaker, is_terminal_account_ban
from app.compat.adapters import antigravity_upstream as _ag_upstream_contract
from app.config_state import get_config as cs_get_config
from app.core.http_pool import _ANTIGRAVITY_ACCOUNT_PROJECTS, _effective_egress_proxy
from app.oauth import (
    _GROK_CLI_USER_AGENT,
    _GROK_CLI_VERSION,
    ensure_fresh_token,
)
from app.services.upstream_headers import _auth_headers_for_key
from app.utils.google_cloudcode_egress import google_cloudcode_sync_post
from app.utils.quota_live import QuotaCache, account_key as _quota_account_key

_QUOTA_PROBE_TIMEOUT_S = 8.0
_QUOTA_CACHE_TTL_S = 60.0
_QUOTA_CACHE: dict = {"ts": 0.0, "providers": {}}

_OAUTH_QUOTA: dict = {}
_OAUTH_PASSIVE_BY_ACCOUNT: dict[tuple[str, str], dict] = {}
_NATIVE_IDE_QUOTA_OBSERVATIONS: dict[str, dict] = {}
_NATIVE_IDE_INFERENCE_STATS: dict[str, dict] = {}
_OAUTH_PROBE_CACHE: dict = {}
_OAUTH_LAST_GOOD: dict = {}
_OAUTH_PROBE_TTL_S = 15.0

_OAUTH_RL_HEADERS = [
    ("anthropic-ratelimit-tokens-remaining", "anthropic-ratelimit-tokens-limit", "tokens"),
    ("anthropic-ratelimit-requests-remaining", "anthropic-ratelimit-requests-limit", "requests"),
    ("x-ratelimit-remaining-tokens", "x-ratelimit-limit-tokens", "tokens"),
    ("x-ratelimit-remaining-requests", "x-ratelimit-limit-requests", "requests"),
]

_ANTIGRAVITY_SUB_CACHE: dict[str, tuple[float, dict]] = {}
_GROK_JWT_TIER_MAP = {
    0: "Free",
    1: "SuperGrok",
    2: "X Basic",
    3: "X Premium",
    4: "X Premium Plus",
    5: "SuperGrok Heavy",
    6: "SuperGrok Lite",
}
_KIMI_LEVEL_MAP = {
    "LEVEL_BASIC": "Moderato",
    "LEVEL_INTERMEDIATE": "Allegretto",
    "LEVEL_ADVANCED": "Allegro",
    "LEVEL_STANDARD": "Vivace",
}

_QUOTA_LIVE_CACHE = QuotaCache()


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


def _normalize_billing(hard_limit: float, total_usage: float) -> dict:
    """Convert one-api/new-api billing values to USD, resolving unit variant."""
    if hard_limit > 10_000:
        hard_usd = hard_limit / 500_000.0
        used_usd = total_usage / 500_000.0
    else:
        hard_usd = hard_limit
        used_usd = total_usage / 100.0
    remaining = max(0.0, hard_usd - used_usd)
    return {
        "hard_limit_usd": round(hard_usd, 2),
        "used_usd": round(used_usd, 2),
        "remaining_usd": round(remaining, 2),
        "remaining_pct": round(100.0 * remaining / hard_usd, 1) if hard_usd > 0 else 0.0,
    }


async def _probe_oneapi_billing(base: str, key: str) -> Optional[dict]:
    """Query billing endpoints for ONE key. None = gateway has no billing API."""
    _auth_headers_for_key = _hook("_auth_headers_for_key", globals()["_auth_headers_for_key"])
    _headers = {
        **_auth_headers_for_key(key),
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json",
    }
    try:
        async with httpx.AsyncClient(
            timeout=_hook("_QUOTA_PROBE_TIMEOUT_S", _QUOTA_PROBE_TIMEOUT_S),
            trust_env=False,
        ) as _hc:
            _sub = await _hc.get(f"{base}/v1/dashboard/billing/subscription", headers=_headers)
            if _sub.status_code != 200:
                return None
            _sj = _sub.json()
            _hard = float(_sj.get("hard_limit_usd") or 0)
            if _hard <= 0:
                return None
            _used = 0.0
            try:
                _usg = await _hc.get(f"{base}/v1/dashboard/billing/usage", headers=_headers)
                if _usg.status_code == 200:
                    _used = float(_usg.json().get("total_usage") or 0)
            except Exception:
                pass
            return _normalize_billing(_hard, _used)
    except Exception:
        return None


def _quota_window_is_valid(window: Any) -> bool:
    """Accept only finite upstream quota percentages in the authoritative path."""
    if not isinstance(window, dict):
        return False
    if isinstance(window.get("remaining_pct"), bool):
        return False
    try:
        value = float(window.get("remaining_pct"))
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and 0.0 <= value <= 100.0


def _quota_has_authoritative_window(value: Any) -> bool:
    return isinstance(value, dict) and any(
        _quota_window_is_valid(value.get(key)) for key in ("five_hour", "weekly")
    )


def _quota_estimate(provider_id: str, conn_index: int) -> dict:
    """Return local request accounting separately from provider quota."""
    local = _compute_local_oauth_windows(provider_id, conn_index)
    return {
        "source": "local_request_estimate",
        "five_hour": local["five_hour"],
        "weekly": local["weekly"],
    }


def _parse_reset_ts(val, now_ts=None) -> tuple[Optional[str], Optional[int]]:
    now = time.time() if now_ts is None else now_ts
    if val is None or val == "":
        return None, None
    try:
        raw = str(val).strip()
        try:
            number = float(raw)
        except ValueError:
            parts = re.findall(r"(\d+(?:\.\d+)?)([dhms])", raw.lower())
            if parts and "".join(n + u for n, u in parts) == raw.lower():
                number = now + sum(
                    float(n) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[u]
                    for n, u in parts
                )
            else:
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                number = (
                    dt.replace(tzinfo=timezone.utc).timestamp()
                    if dt.tzinfo is None
                    else dt.timestamp()
                )
        else:
            if number <= 0:
                return None, None
            if number >= 100_000_000_000:
                number /= 1000.0
            elif number < 1_000_000_000:
                number += now
        if not math.isfinite(number):
            return None, None
        return (
            datetime.fromtimestamp(number, timezone.utc).isoformat().replace("+00:00", "Z"),
            max(0, int(number - now)),
        )
    except (ValueError, TypeError, OverflowError, OSError):
        return None, None


def _make_window_obj(
    label: str,
    remaining_pct: float,
    reset_val=None,
    reset_after_s=None,
    used=None,
    total=None,
) -> dict:
    if isinstance(remaining_pct, bool):
        raise ValueError("invalid_quota_percentage")
    rem = float(remaining_pct)
    if not math.isfinite(rem) or not 0.0 <= rem <= 100.0:
        raise ValueError("invalid_quota_percentage")
    rem = round(rem, 1)
    reset_at, reset_in = _parse_reset_ts(reset_val)
    if reset_at is None and reset_after_s is not None:
        reset_at, reset_in = _parse_reset_ts(f"{max(0.0, float(reset_after_s))}s")
    return {
        "label": label,
        "remaining_pct": rem,
        "used_pct": round(100.0 - rem, 1),
        "used": used,
        "total": total,
        "reset_at": reset_at,
        "reset_in_seconds": reset_in,
    }


def _compute_local_oauth_windows(provider_id: str, conn_index: int) -> dict:
    now_m = time.monotonic()
    with _oauth_antiban._CONNECTION_USAGE_LOCK:
        usage = list(
            _oauth_antiban._CONNECTION_USAGE.get((str(provider_id), int(conn_index))) or []
        )
    result = {}
    for key, label, seconds in (("five_hour", "5h", 18000), ("weekly", "7d", 604800)):
        entries = [(ts, tokens) for ts, tokens in usage if ts >= now_m - seconds]
        result[key] = {
            "label": label,
            "observed_requests": len(entries),
            "observed_tokens": sum(tokens for _, tokens in entries),
        }
    return result


def _merge_oauth_windows(provider_id, conn_index, active=None):
    oauth_quota = _hook("_OAUTH_QUOTA", _OAUTH_QUOTA)
    passive_by_acct = _hook("_OAUTH_PASSIVE_BY_ACCOUNT", _OAUTH_PASSIVE_BY_ACCOUNT)
    result = copy.deepcopy(active or {})
    live = oauth_quota.get(str(provider_id), {}).get(int(conn_index), {})
    if isinstance(active, dict) and active.get("account_key"):
        live = passive_by_acct.get((str(provider_id), active["account_key"]), live)
        if live.get("account_key") != active["account_key"]:
            live = {}
    if live and live.get("updated_at", 0) >= result.get("updated_at", 0):
        result.update(live)
        result["source"] = "oauth_live"
        if live.get("remaining_pct") is not None and not result.get("five_hour"):
            result["five_hour"] = _make_window_obj(
                "5h", float(live["remaining_pct"]), reset_val=live.get("window_reset")
            )
    for key in ("five_hour", "weekly"):
        window = result.get(key)
        if not isinstance(window, dict):
            result.pop(key, None)
            continue
        if window.get("reset_at"):
            window["reset_at"], window["reset_in_seconds"] = _parse_reset_ts(
                window["reset_at"]
            )
        if not _quota_window_is_valid(window):
            result.pop(key, None)
    if isinstance(result.get("groups"), dict):
        merged_groups = {}
        for g_key, g_raw_value in result["groups"].items():
            if not isinstance(g_raw_value, dict):
                continue
            g_out = {"label": g_raw_value.get("label") or g_key.title()}
            for w_key in ("five_hour", "weekly"):
                w_raw = g_raw_value.get(w_key)
                if isinstance(w_raw, dict) and _quota_window_is_valid(w_raw):
                    w_copy = dict(w_raw)
                    if w_copy.get("reset_at"):
                        w_copy["reset_at"], w_copy["reset_in_seconds"] = _parse_reset_ts(
                            w_copy["reset_at"]
                        )
                    g_out[w_key] = w_copy
            if len(g_out) > 1:
                merged_groups[g_key] = g_out
        result["groups"] = merged_groups
    if _quota_has_authoritative_window(result):
        windows = [
            result[key]["remaining_pct"]
            for key in ("five_hour", "weekly")
            if _quota_window_is_valid(result.get(key))
        ]
        result["remaining_pct"] = round(min(windows), 1)
        result["metric"] = result.get("metric") or "5h/7d"
        result["source"] = result.get("source") or "oauth_upstream"
    else:
        result["remaining_pct"] = None
        result["source"] = result.get("source") or "unavailable"
        result["estimate"] = _quota_estimate(provider_id, conn_index)
    if result.get("updated_at"):
        result.setdefault("observed_at", result["updated_at"])
    return result


def _capture_rate_limit_headers(provider: str, conn_index, headers) -> None:
    if conn_index is None:
        return
    try:
        h = {str(k).lower(): v for k, v in headers.items()}
        entry = {}
        for suffix, label, used_key, reset_keys in (
            ("5h", "5h", "anthropic-ratelimit-unified-5h-utilization", ("anthropic-ratelimit-unified-5h-reset",)),
            ("7d", "7d", "anthropic-ratelimit-unified-7d-utilization", ("anthropic-ratelimit-unified-7d-reset",)),
            ("7d_sonnet", "7d_sonnet", "anthropic-ratelimit-unified-7d_sonnet-utilization", ("anthropic-ratelimit-unified-7d_sonnet-reset",)),
        ):
            raw = str(h.get(used_key, ""))
            if raw:
                used = float(raw)
                if 0 < used <= 1.0 and "." in raw:
                    used *= 100
                _win_key = (
                    "five_hour"
                    if suffix == "5h"
                    else ("weekly" if suffix == "7d" else "weekly_sonnet")
                )
                entry[_win_key] = _make_window_obj(
                    label, 100 - used, reset_val=h.get(reset_keys[0])
                )
        for _hdr_k, _dst_k in (
            ("anthropic-ratelimit-unified-overage-status", "overage_status"),
            ("anthropic-ratelimit-unified-overage-disabled-reason", "overage_disabled_reason"),
            ("anthropic-ratelimit-unified-representative-claim", "representative_claim"),
            ("anthropic-ratelimit-unified-status", "unified_status"),
        ):
            if h.get(_hdr_k):
                entry[_dst_k] = str(h[_hdr_k]).strip()
        for window, label, used_key, reset_at, reset_after in (
            (
                "five_hour",
                "5h",
                "x-codex-primary-used-percent",
                "x-codex-primary-reset-at",
                "x-codex-primary-reset-after-seconds",
            ),
            (
                "weekly",
                "7d",
                "x-codex-secondary-used-percent",
                "x-codex-secondary-reset-at",
                "x-codex-secondary-reset-after-seconds",
            ),
        ):
            if h.get(used_key) is not None:
                entry[window] = _make_window_obj(
                    label,
                    100 - float(h[used_key]),
                    reset_val=h.get(reset_at),
                    reset_after_s=h.get(reset_after),
                )
        for rem_k, lim_k, metric in _OAUTH_RL_HEADERS:
            try:
                rem, lim = float(h.get(rem_k, "nan")), float(h.get(lim_k, "nan"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(rem) and math.isfinite(lim) and lim > 0 and 0 <= rem <= lim:
                entry.update(
                    remaining_pct=round(100 * max(0, rem) / lim, 1),
                    metric=metric,
                    window_reset=h.get(rem_k.replace("remaining", "reset")),
                )
                entry.setdefault(
                    "five_hour",
                    _make_window_obj(
                        "5h",
                        100 * max(0, rem) / lim,
                        reset_val=entry["window_reset"],
                        used=lim - rem,
                        total=lim,
                    ),
                )
                break
        if entry:
            entry["updated_at"] = time.time()
            cfg = _hook("cs_get_config", cs_get_config)()
            connections = (
                ((cfg.get("providers") or {}).get(str(provider)) or {}).get("connections")
                or []
            )
            if int(conn_index) < len(connections):
                entry["account_key"] = _quota_account_key(
                    connections[int(conn_index)], int(conn_index)
                )
            oauth_quota = _hook("_OAUTH_QUOTA", _OAUTH_QUOTA)
            passive_by_acct = _hook("_OAUTH_PASSIVE_BY_ACCOUNT", _OAUTH_PASSIVE_BY_ACCOUNT)
            oauth_quota.setdefault(str(provider), {})[int(conn_index)] = entry
            if entry.get("account_key"):
                passive_by_acct[(str(provider), entry["account_key"])] = entry
    except Exception:
        pass


def _oauth_conn_cache_key(conn: dict, conn_index: int) -> str:
    """Share the account identity contract across active and passive caches."""
    return _quota_account_key(conn, conn_index)


def _decode_jwt_claims(token: str) -> dict:
    if not token or not isinstance(token, str) or token.count(".") != 2:
        return {}
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        val = json.loads(_b64.urlsafe_b64decode(payload.encode("ascii")))
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def _unbox_val(val):
    if isinstance(val, dict) and "val" in val:
        return val.get("val")
    return val


def _normalize_oauth_tier(
    provider_id: str,
    raw_plan: str | None = None,
    conn: dict | None = None,
    extra: dict | None = None,
) -> str | None:
    provider = str(provider_id or "").lower()
    pd = (conn.get("provider_data") if isinstance(conn, dict) else None) or {}
    if not isinstance(pd, dict):
        pd = {}
    extra = extra if isinstance(extra, dict) else {}
    tok = (
        str((conn or {}).get("api_key") or (conn or {}).get("access_token") or "")
        if isinstance(conn, dict)
        else ""
    )
    id_tok = str((conn or {}).get("id_token") or pd.get("id_token") or pd.get("idToken") or "")
    jwt_claims = _decode_jwt_claims(id_tok) or _decode_jwt_claims(tok)

    if provider in ("antigravity", "gemini-cli"):
        paid_tier = extra.get("paidTier") if isinstance(extra.get("paidTier"), dict) else {}
        paid_id = str(paid_tier.get("id") or "").strip().lower()
        paid_txt = f"{paid_id} {paid_tier.get('name', '')} {paid_tier.get('description', '')}".strip().lower()
        if paid_id and paid_id != "free-tier":
            if "ultra" in paid_txt:
                return "Ultra"
            if "pro" in paid_txt and "trial" in paid_txt:
                return "Pro Trial"
            if "plus" in paid_txt:
                return "Plus"
            if "pro" in paid_txt:
                return "Pro"
            if "enterprise" in paid_txt:
                return "Enterprise"
            if "business" in paid_txt or "standard" in paid_txt:
                return "Business"
        cur_tier = extra.get("currentTier") if isinstance(extra.get("currentTier"), dict) else {}
        def_tier = {}
        for t in extra.get("allowedTiers") or []:
            if isinstance(t, dict) and t.get("isDefault"):
                def_tier = t
                break
        tier_txt = f"{raw_plan or ''} {cur_tier.get('id', '')} {cur_tier.get('name', '')} {def_tier.get('id', '')} {def_tier.get('name', '')} {pd.get('plan_type', '')} {pd.get('tier', '')}".strip().lower()
        if "ultra" in tier_txt:
            return "Ultra"
        if "pro" in tier_txt and "trial" in tier_txt:
            return "Pro Trial"
        if "plus" in tier_txt:
            return "Plus"
        if "pro" in tier_txt:
            return "Pro"
        if "enterprise" in tier_txt:
            return "Enterprise"
        if any(k in tier_txt for k in ("free", "legacy", "individual")) or cur_tier.get(
            "upgradeSubscriptionType"
        ):
            return "Free"
        if "business" in tier_txt or "standard" in tier_txt:
            return "Business"
        return None

    if provider == "codex":
        auth_claim = jwt_claims.get("https://api.openai.com/auth")
        jwt_plan = (
            auth_claim.get("chatgpt_plan_type")
            if isinstance(auth_claim, dict)
            else jwt_claims.get("plan_type")
        )
        summary_plan = (
            (extra.get("summary") or {}).get("plan")
            if isinstance(extra.get("summary"), dict)
            else None
        )
        candidates = [
            raw_plan,
            extra.get("plan_type"),
            extra.get("planType"),
            summary_plan,
            pd.get("chatgptPlanType"),
            pd.get("plan_type"),
            pd.get("planType"),
            jwt_plan,
        ]
        combined = " ".join(str(c) for c in candidates if c).strip().lower()
        promo_txt = f"{combined} {extra.get('promo', '')} {pd.get('plan_multiplier', '')} {pd.get('tier', '')}".lower()
        if not combined:
            return None
        if "50x" in promo_txt or "x50" in promo_txt:
            return "Pro x50"
        if "20x" in promo_txt or "x20" in promo_txt:
            return "Pro x20"
        if "5x" in promo_txt or "x5" in promo_txt:
            return "Pro x5"
        if "pro" in combined:
            return "Pro"
        if "plus" in combined:
            return "Plus"
        if "k12" in combined or "k-12" in combined:
            return "K12"
        if "edu" in combined:
            return "Edu"
        if "go" in combined:
            return "Go"
        if "team" in combined:
            return "Team"
        if "enterprise" in combined:
            return "Enterprise"
        if "business" in combined:
            return "Business"
        if "free" in combined:
            return "Free"
        return str(candidates[0] or combined).strip().title()

    if provider in ("grok-cli", "xai"):
        acc_claims = _decode_jwt_claims(tok) or jwt_claims
        tier_num = acc_claims.get("tier")
        if isinstance(tier_num, int) and tier_num in _GROK_JWT_TIER_MAP:
            return _GROK_JWT_TIER_MAP[tier_num]
        sub_tier = (
            raw_plan
            or extra.get("subscriptionTier")
            or (extra.get("config") or {}).get("subscriptionTier")
            if isinstance(extra.get("config"), dict)
            else extra.get("subscriptionTier")
        )
        sub_tier = sub_tier or pd.get("subscriptionTier") or pd.get("plan_type")
        if isinstance(sub_tier, str) and sub_tier.strip():
            s = sub_tier.strip()
            low = s.lower()
            if "heavy" in low:
                return "SuperGrok Heavy"
            if "lite" in low:
                return "SuperGrok Lite"
            if "supergrok" in low:
                return "SuperGrok"
            if "premium" in low and ("plus" in low or "+" in low):
                return "X Premium+"
            if "premium" in low:
                return "X Premium"
            if "basic" in low:
                return "X Basic"
            if "free" in low:
                return "Free"
            return s
        if extra.get("hasGrokCodeAccess") is True or pd.get("hasGrokCodeAccess") is True:
            return "Grok Code"
        return None

    if provider in ("kiro", "kiro-import"):
        sub_info = (
            extra.get("subscriptionInfo")
            if isinstance(extra.get("subscriptionInfo"), dict)
            else {}
        )
        title = str(
            raw_plan
            or sub_info.get("subscriptionTitle")
            or pd.get("subscriptionTitle")
            or pd.get("plan_type")
            or ""
        ).strip()
        up = title.upper()
        if "PRO+" in up or "PRO_PLUS" in up or "PROPLUS" in up:
            return "Pro+"
        if "POWER" in up:
            return "Power"
        if "PRO" in up and "TRIAL" in up:
            return "Pro Trial"
        if "PRO" in up:
            return "Pro"
        if "TRIAL" in up:
            return "Free Trial"
        if "FREE" in up:
            return "Free"
        for item in extra.get("usageBreakdownList") or []:
            if isinstance(item, dict) and isinstance(item.get("freeTrialInfo"), dict):
                ft = item["freeTrialInfo"]
                if (
                    float(ft.get("usageLimitWithPrecision") or 0) > 0
                    and str(ft.get("freeTrialStatus") or "").upper() != "EXPIRED"
                ):
                    return "Free Trial"
        if title:
            return title.replace("KIRO ", "").replace("Kiro ", "").strip().title()
        return None

    if provider == "cursor":
        plan_info = extra.get("planInfo") if isinstance(extra.get("planInfo"), dict) else {}
        sub_obj = extra.get("sub") if isinstance(extra.get("sub"), dict) else {}
        p_txt = str(
            raw_plan
            or plan_info.get("planName")
            or extra.get("planName")
            or sub_obj.get("planName")
            or pd.get("plan_type")
            or ""
        ).strip()
        low = p_txt.lower()
        if "ultra" in low:
            return "Ultra"
        if "business" in low or "team" in low:
            return "Business"
        if "pro" in low and "trial" in low:
            return "Pro Trial"
        if "trial" in low:
            return "Free Trial"
        if "pro+" in low or "pro_plus" in low:
            return "Pro+"
        if "pro" in low:
            return "Pro"
        if "free" in low or "hobby" in low:
            return "Free"
        return p_txt.title() if p_txt else None

    if provider == "claude":
        p_txt = str(
            raw_plan
            or extra.get("tier")
            or extra.get("plan")
            or extra.get("subscription_type")
            or pd.get("plan_type")
            or pd.get("rateLimitTier")
            or ""
        ).strip()
        low = p_txt.lower()
        if "20x" in low or "max_20" in low or "max20" in low:
            return "Max 20x"
        if "5x" in low or "max_5" in low or "max5" in low:
            return "Max 5x"
        if "max" in low:
            return "Max"
        if "enterprise" in low:
            return "Enterprise"
        if "team" in low:
            return "Team"
        if "pro" in low:
            return "Pro"
        if "free" in low:
            return "Free"
        return p_txt if p_txt else None

    if provider == "github":
        sku = str(extra.get("access_type_sku") or extra.get("accessTypeSku") or "")
        c_plan = str(
            raw_plan
            or extra.get("copilot_plan")
            or extra.get("copilotPlan")
            or pd.get("plan_type")
            or ""
        )
        comb = f"{sku} {c_plan}".strip().upper()
        if "PRO+" in comb or "PRO_PLUS" in comb or "PROPLUS" in comb:
            return "Pro+"
        if "ENTERPRISE" in comb:
            return "Enterprise"
        if "BUSINESS" in comb:
            return "Business"
        if "STUDENT" in comb:
            return "Student"
        if "FREE" in comb:
            return "Free"
        if "PRO" in comb or "INDIVIDUAL" in comb:
            return "Pro"
        return None

    if provider in ("kimi", "kimi-coding"):
        user_obj = extra.get("user") if isinstance(extra.get("user"), dict) else {}
        mem_obj = (
            user_obj.get("membership") if isinstance(user_obj.get("membership"), dict) else {}
        )
        lvl = str(raw_plan or mem_obj.get("level") or pd.get("plan_type") or "").strip()
        if lvl in _KIMI_LEVEL_MAP:
            return _KIMI_LEVEL_MAP[lvl]
        if lvl.startswith("LEVEL_"):
            return lvl.replace("LEVEL_", "").title()
        return lvl if lvl else None

    fallback = str(raw_plan or pd.get("plan_type") or pd.get("tier") or "").strip()
    return fallback if fallback else None


def _quota_failure(previous: dict, category: str, status=None, conn=None) -> dict:
    result = copy.deepcopy(previous or {})
    result.update(
        error=category,
        status=status,
        stale=bool(result.get("observed_at")),
        last_attempt_at=time.time(),
    )
    result.setdefault("remaining_pct", None)
    result.setdefault("source", "unavailable")
    result.setdefault("observed_at", None)
    if conn is not None:
        from app.oauth import _is_token_expired

        result.update(
            credential_present=bool(conn.get("api_key") or conn.get("access_token")),
            token_expired=_is_token_expired(conn.get("expires_at")),
        )
    return result


def _quota_blocked(provider_id, conn_index, conn, prov_cfg):
    if prov_cfg.get("enabled") is False or conn.get("enabled") is False:
        return "disabled"
    pd = conn.get("provider_data") or {}
    if pd.get("quarantined") is True:
        return "quarantined"
    breaker = _hook("get_breaker", get_breaker)()
    if pd.get("tos_banned") is True or (
        breaker is not None
        and f"{provider_id}/{conn_index}" in getattr(breaker, "banned_connections", {})
    ):
        return "banned"
    return None


def _probe_oauth_quota(
    provider_id: str,
    conn_index: int,
    conn: dict,
    force: bool = False,
    prov_cfg: Optional[dict] = None,
) -> dict:
    probe_cache = _hook("_OAUTH_PROBE_CACHE", _OAUTH_PROBE_CACHE)
    last_good_map = _hook("_OAUTH_LAST_GOOD", _OAUTH_LAST_GOOD)
    probe_ttl = _hook("_OAUTH_PROBE_TTL_S", _OAUTH_PROBE_TTL_S)
    eff_proxy_fn = _hook("_effective_egress_proxy", _effective_egress_proxy)
    sub_cache = _hook("_ANTIGRAVITY_SUB_CACHE", _ANTIGRAVITY_SUB_CACHE)
    acct_projects = _hook("_ANTIGRAVITY_ACCOUNT_PROJECTS", _ANTIGRAVITY_ACCOUNT_PROJECTS)

    key = (str(provider_id), _oauth_conn_cache_key(conn, conn_index))
    now = time.time()
    cached = probe_cache.get(key)
    last_good = last_good_map.get(key)
    if cached and not force and now - cached[0] < probe_ttl:
        try:
            return _merge_oauth_windows(provider_id, conn_index, cached[1])
        except (ValueError, TypeError):
            return copy.deepcopy(cached[1])
    active = {"account_key": _quota_account_key(conn, conn_index)}
    response = None
    probe_error = None
    pd = (conn.get("provider_data") if isinstance(conn, dict) else None) or {}
    if not isinstance(pd, dict):
        pd = {}
    token = str(conn.get("api_key") or conn.get("access_token") or "").strip()
    if token.startswith("enc:"):
        return _quota_failure(last_good or {}, "credential_unavailable", conn=conn)
    blocked = _quota_blocked(
        provider_id, conn_index, conn, prov_cfg if isinstance(prov_cfg, dict) else {}
    )
    if blocked:
        return _quota_failure(last_good or {}, blocked, conn=conn)
    detected_plan = _normalize_oauth_tier(provider_id, None, conn)
    try:
        provider = str(provider_id).lower()
        if token and provider in ("claude", "claude-code", "claude_code", "claudecode"):
            _claude_probe_hdrs = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "anthropic-beta": "oauth-2025-04-20",
                "anthropic-version": "2023-06-01",
                "User-Agent": "claude-code/2.1.216",
            }
            _claude_probe_proxy = eff_proxy_fn(conn, provider_id)
            _claude_usage_url = "https://api.anthropic.com/api/oauth/usage?cedar_ember=1"
            _httpx_get_patched = (
                hasattr(httpx.get, "_mock_name")
                or getattr(httpx.get, "__module__", "") != "httpx._api"
            )
            if _claude_probe_proxy and not _httpx_get_patched:
                with httpx.Client(
                    proxy=_claude_probe_proxy, timeout=4.5, trust_env=False
                ) as _cl_pclient:
                    response = _cl_pclient.get(_claude_usage_url, headers=_claude_probe_hdrs)
            else:
                response = httpx.get(
                    _claude_usage_url, headers=_claude_probe_hdrs, timeout=4.5
                )
            if response.status_code in (400, 401, 403) and _oauth_antiban.is_claude_terminal_ban(
                "claude", response.status_code, getattr(response, "text", "")
            ):
                if isinstance(conn, dict):
                    _cpd = conn.setdefault("provider_data", {})
                    _cpd["quarantined"] = True
                    _cpd["tos_banned"] = True
                _cb_cl = _hook("get_breaker", get_breaker)()
                if _cb_cl is not None:
                    _cb_cl.record_outcome(
                        provider_id,
                        "_quota",
                        conn_index,
                        response.status_code,
                        error_msg=getattr(response, "text", ""),
                    )
            data = response.json() if response.status_code == 200 else {}
            if isinstance(data, dict) and isinstance(data.get("extra_usage"), dict):
                _eu = data["extra_usage"]
                active["extra_usage"] = {
                    "is_enabled": bool(_eu.get("is_enabled")),
                    "used_credits": _eu.get("used_credits"),
                    "monthly_limit": _eu.get("monthly_limit"),
                    "utilization": _eu.get("utilization"),
                }

            if isinstance(data, dict):
                for source, target, label in (
                    ("five_hour", "five_hour", "5h"),
                    ("seven_day", "weekly", "7d"),
                ):
                    item = data.get(source) or {}
                    if isinstance(item, dict) and item.get("utilization") is not None:
                        used_pct = float(item.get("utilization") or 0)
                        if 0 < used_pct <= 1.0:
                            used_pct *= 100.0
                        active[target] = _make_window_obj(
                            label,
                            max(0.0, min(100.0, 100.0 - used_pct)),
                            reset_val=item.get("resets_at") or item.get("reset_at"),
                        )
                if not active.get("five_hour") and data.get("limits"):
                    raw_lims = data["limits"]
                    if isinstance(raw_lims, dict):
                        for sources, target, label in (
                            (("five_hour", "primary"), "five_hour", "5h"),
                            (("seven_day", "secondary"), "weekly", "7d"),
                        ):
                            for sk in sources:
                                w = raw_lims.get(sk)
                                if isinstance(w, dict) and (
                                    w.get("remaining_percentage") is not None
                                    or w.get("utilization") is not None
                                ):
                                    rem = (
                                        float(w["remaining_percentage"])
                                        if w.get("remaining_percentage") is not None
                                        else (100.0 - float(w.get("utilization") or 0))
                                    )
                                    active[target] = _make_window_obj(
                                        label,
                                        rem,
                                        reset_val=w.get("resets_at") or w.get("reset_at"),
                                    )
                                    break
                    elif isinstance(raw_lims, list):
                        for item in raw_lims:
                            if not isinstance(item, dict):
                                continue
                            kind = str(item.get("kind") or item.get("type") or "").strip().lower()
                            target = (
                                "weekly"
                                if any(x in kind for x in ("week", "7d", "fable"))
                                else "five_hour"
                            )
                            rem = None
                            if item.get("remaining_percentage") is not None:
                                rem = float(item["remaining_percentage"])
                            elif item.get("utilization") is not None:
                                u_val = float(item["utilization"] or 0)
                                if 0 < u_val <= 1.0:
                                    u_val *= 100.0
                                rem = max(0.0, min(100.0, 100.0 - u_val))
                            elif item.get("percent") is not None:
                                p_val = float(item["percent"] or 0)
                                if 0 < p_val <= 1.0:
                                    p_val *= 100.0
                                rem = max(0.0, min(100.0, 100.0 - p_val))
                            if rem is not None and (
                                target not in active or rem < active[target]["remaining_pct"]
                            ):
                                active[target] = _make_window_obj(
                                    "7d" if target == "weekly" else "5h",
                                    rem,
                                    reset_val=item.get("resets_at") or item.get("reset_at"),
                                )
                detected_plan = _normalize_oauth_tier(provider, None, conn, data) or detected_plan
        elif token and provider == "codex":
            headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
            account_id = str(
                pd.get("chatgptAccountId")
                or pd.get("chatgpt_account_id")
                or pd.get("account_id")
                or pd.get("workspaceId")
                or ""
            ).strip()
            if not account_id:
                claims = _decode_jwt_claims(
                    str(conn.get("id_token") or pd.get("id_token") or pd.get("idToken") or "")
                ) or _decode_jwt_claims(token)
                auth_obj = claims.get("https://api.openai.com/auth")
                if isinstance(auth_obj, dict) and auth_obj.get("chatgpt_account_id"):
                    account_id = str(auth_obj["chatgpt_account_id"]).strip()
            if account_id:
                headers["ChatGPT-Account-ID"] = account_id
            response = httpx.get(
                "https://chatgpt.com/backend-api/wham/usage", headers=headers, timeout=4.5
            )
            raw_data = response.json() if response.status_code == 200 else {}
            if isinstance(raw_data, dict):
                rl = (
                    raw_data.get("rate_limit")
                    or raw_data.get("rateLimit")
                    or (
                        (raw_data.get("rate_limits") or {}).get("codex")
                        if isinstance(raw_data.get("rate_limits"), dict)
                        else None
                    )
                    or (
                        ((raw_data.get("rate_limits_by_limit_id") or {}).get("codex") or {}).get(
                            "rate_limit"
                        )
                        if isinstance(raw_data.get("rate_limits_by_limit_id"), dict)
                        else None
                    )
                    or {}
                )
                if isinstance(rl, dict):
                    for sources, target, label in (
                        (("primary_window", "primaryWindow", "primary"), "five_hour", "5h"),
                        (("secondary_window", "secondaryWindow", "secondary"), "weekly", "7d"),
                    ):
                        item = next(
                            (rl.get(k) for k in sources if isinstance(rl.get(k), dict)),
                            None,
                        )
                        if isinstance(item, dict):
                            used_raw = item.get("used_percent", item.get("usedPercent"))
                            if used_raw is None and item.get("percent_used") is not None:
                                p_val = float(item["percent_used"])
                                used_raw = p_val * 100.0 if 0 < p_val <= 1.0 else p_val
                            if used_raw is not None:
                                active[target] = _make_window_obj(
                                    label,
                                    100.0 - float(used_raw),
                                    reset_val=item.get("reset_at")
                                    or item.get("resets_at")
                                    or item.get("resetAt"),
                                    reset_after_s=item.get("reset_after_seconds")
                                    or item.get("resetAfterSeconds"),
                                )
                detected_plan = (
                    _normalize_oauth_tier(provider, None, conn, raw_data) or detected_plan
                )
        elif token and provider in ("antigravity", "gemini-cli"):
            from app.utils.google_cloudcode_egress import google_cloudcode_sync_post
            _cb_inst = _hook("get_breaker", get_breaker)()
            _is_banned_conn = bool(
                (isinstance(conn, dict) and conn.get("enabled") is False)
                or pd.get("tos_banned") is True
                or (
                    _cb_inst is not None
                    and f"{provider_id}/{conn_index}"
                    in getattr(_cb_inst, "banned_connections", {})
                )
            )
            if _is_banned_conn:
                result = _merge_oauth_windows(provider_id, conn_index, active)
                if detected_plan:
                    result["plan"] = detected_plan
                probe_cache[key] = (now, result)
                return result
            project_id = str(
                pd.get("project_id")
                or pd.get("projectId")
                or conn.get("project_id")
                or conn.get("projectId")
                or ""
            ).strip()
            ag_contract = _hook("_ag_upstream_contract", _ag_upstream_contract)
            ag_ua = getattr(
                ag_contract,
                "ANTIGRAVITY_UPSTREAM_UA",
                "antigravity/hub/2.33.0 windows/amd64",
            )
            _probe_proxy = eff_proxy_fn(conn, provider_id)
            sub_cache_key = _oauth_conn_cache_key(conn, conn_index)
            sub_cached = sub_cache.get(sub_cache_key)
            sub_data = (
                sub_cached[1]
                if (sub_cached and not force and now - sub_cached[0] < 300.0)
                else None
            )
            if sub_data is None:
                try:
                    sub_resp = google_cloudcode_sync_post(
                        "https://daily-cloudcode-pa.googleapis.com/v1internal:loadCodeAssist",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                            "User-Agent": ag_ua,
                        },
                        json={"metadata": {"ideType": "ANTIGRAVITY"}, "mode": 1},
                        timeout=4.5,
                        proxy_url=_probe_proxy,
                    )
                    if sub_resp.status_code == 200 and isinstance(sub_resp.json(), dict):
                        sub_data = sub_resp.json()
                        sub_cache[sub_cache_key] = (now, sub_data)
                    elif sub_resp.status_code in (401, 403) and is_terminal_account_ban(
                        sub_resp.status_code, getattr(sub_resp, "text", "")
                    ):
                        if isinstance(conn, dict):
                            conn.setdefault("provider_data", {})["tos_banned"] = True
                        if _cb_inst is not None:
                            _cb_inst.record_outcome(
                                provider_id,
                                "_quota",
                                conn_index,
                                sub_resp.status_code,
                                error_msg=getattr(sub_resp, "text", ""),
                            )
                        result = _merge_oauth_windows(provider_id, conn_index, active)
                        probe_cache[key] = (now, result)
                        return result
                except Exception:
                    sub_data = None
            if isinstance(sub_data, dict):
                detected_plan = (
                    _normalize_oauth_tier(provider, None, conn, sub_data) or detected_plan
                )
                if not project_id:
                    cp = sub_data.get("cloudaicompanionProject")
                    if isinstance(cp, dict) and cp.get("id"):
                        project_id = str(cp["id"]).strip()
                    elif isinstance(cp, str) and cp.strip():
                        project_id = cp.strip()
            if project_id and isinstance(conn, dict):
                _conn_pd = conn.get("provider_data")
                if not isinstance(_conn_pd, dict):
                    _conn_pd = {}
                    conn["provider_data"] = _conn_pd
                if not _conn_pd.get("project_id"):
                    _conn_pd["project_id"] = project_id
                try:
                    _acct_key = _oauth_antiban.extract_account_id(conn, conn_index)
                    if _acct_key:
                        acct_projects[_acct_key] = project_id
                except Exception:
                    pass

            url = "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuotaSummary"
            response = google_cloudcode_sync_post(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "User-Agent": ag_ua,
                },
                json={"project": project_id} if project_id else {},
                timeout=4.5,
                proxy_url=_probe_proxy,
            )
            if response.status_code in (401, 403) and is_terminal_account_ban(
                response.status_code, getattr(response, "text", "")
            ):
                if isinstance(conn, dict):
                    conn.setdefault("provider_data", {})["tos_banned"] = True
                if _cb_inst is not None:
                    _cb_inst.record_outcome(
                        provider_id,
                        "_quota",
                        conn_index,
                        response.status_code,
                        error_msg=getattr(response, "text", ""),
                    )
            data = response.json() if response.status_code == 200 else {}
            if not isinstance(data, dict):
                data = {}
            if not sub_data and any(
                k in data for k in ("paidTier", "currentTier", "allowedTiers")
            ):
                detected_plan = _normalize_oauth_tier(provider, None, conn, data) or detected_plan
            groups_out = {"google": {"label": "Google"}, "claude": {"label": "Claude"}}
            parsed_any = False
            raw_groups = list(
                data.get("groups") or (data.get("quotaSummary") or {}).get("groups") or []
            )
            if data.get("buckets"):
                raw_groups.append(
                    {"displayName": "Google", "buckets": list(data.get("buckets") or [])}
                )
            if not raw_groups and provider == "gemini-cli" and project_id:
                try:
                    g_resp = google_cloudcode_sync_post(
                        "https://daily-cloudcode-pa.googleapis.com/v1internal:retrieveUserQuota",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                            "User-Agent": ag_ua,
                        },
                        json={"project": project_id},
                        timeout=4.5,
                        proxy_url=_probe_proxy,
                    )
                    if g_resp.status_code in (401, 403) and is_terminal_account_ban(
                        g_resp.status_code, getattr(g_resp, "text", "")
                    ):
                        if isinstance(conn, dict):
                            conn.setdefault("provider_data", {})["quarantined"] = True
                        if _cb_inst is not None:
                            _cb_inst.record_outcome(
                                provider_id,
                                "_quota",
                                conn_index,
                                g_resp.status_code,
                                error_msg=getattr(g_resp, "text", ""),
                            )
                    elif (
                        g_resp.status_code == 200
                        and isinstance(g_resp.json(), dict)
                        and g_resp.json().get("buckets")
                    ):
                        raw_groups.append(
                            {
                                "displayName": "Google",
                                "buckets": list(g_resp.json().get("buckets") or []),
                            }
                        )
                except Exception:
                    pass
            group_candidates = {
                ("google", "five_hour"): {"chat": [], "fallback": [], "disabled": []},
                ("google", "weekly"): {"chat": [], "fallback": [], "disabled": []},
                ("claude", "five_hour"): {"chat": [], "fallback": [], "disabled": []},
                ("claude", "weekly"): {"chat": [], "fallback": [], "disabled": []},
            }
            top_candidates = {
                "five_hour": {"chat": [], "fallback": [], "disabled": []},
                "weekly": {"chat": [], "fallback": [], "disabled": []},
            }

            for grp in raw_groups:
                if not isinstance(grp, dict):
                    continue
                grp_name = f"{grp.get('displayName', '')} {grp.get('name', '')}".lower()
                for pos, item in enumerate(grp.get("buckets") or []):
                    if not isinstance(item, dict) or item.get("remainingFraction") is None:
                        continue
                    item_hint = f"{grp_name} {item.get('bucketId', '')} {item.get('id', '')} {item.get('modelId', '')}".lower()
                    grp_key = (
                        "claude"
                        if any(
                            x in item_hint
                            for x in ("claude", "gpt", "3p", "anthropic", "openai", "third")
                        )
                        else "google"
                    )
                    win_hint = f"{item.get('window', '')} {item.get('bucketId', '')} {item.get('displayName', '')} {item}".lower()
                    target = (
                        "weekly"
                        if any(x in win_hint for x in ("week", "7d"))
                        else (
                            "five_hour"
                            if any(x in win_hint for x in ("five", "5h"))
                            else ("five_hour" if pos == 0 else "weekly")
                        )
                    )
                    rem_frac = float(item["remainingFraction"])
                    if (
                        isinstance(item["remainingFraction"], bool)
                        or not math.isfinite(rem_frac)
                        or not 0 <= rem_frac <= 1
                    ):
                        continue
                    reset_val = (
                        None
                        if (
                            rem_frac >= 1.0
                            and not item.get("description")
                            and item.get("bucketId")
                        )
                        else item.get("resetTime")
                    )
                    win_obj = _make_window_obj(
                        "7d" if target == "weekly" else "5h",
                        rem_frac * 100.0,
                        reset_val=reset_val,
                    )

                    is_disabled = bool(item.get("disabled"))
                    aux_markers = (
                        "autocomplete",
                        "tab_completion",
                        "tab-completion",
                        "code_completion",
                        "code-completion",
                        "grounding",
                        "search_grounding",
                        "web_search",
                        "indexer",
                        "corpus",
                        "embedding",
                        "embed",
                        "tool",
                    )
                    is_aux = any(m in item_hint for m in aux_markers) or (
                        "completion" in item_hint
                        and "chat_completion" not in item_hint
                        and "chat completion" not in item_hint
                    )

                    tokens = set(re.findall(r"[a-z0-9]+", item_hint))
                    has_chat_token = bool(
                        tokens
                        & {
                            "gemini",
                            "claude",
                            "gpt",
                            "sonnet",
                            "opus",
                            "haiku",
                            "flash",
                            "pro",
                            "chat",
                            "carbon",
                            "argon",
                            "neon",
                            "hydrogen",
                            "ultra",
                            "o1",
                            "o3",
                            "o4",
                        }
                        or any(t.startswith("gemini") for t in tokens)
                    )
                    has_model_id = bool(item.get("modelId") or item.get("id"))
                    is_chat = (not is_aux) and (has_chat_token or not has_model_id)

                    if not is_aux:
                        cand_tier = (
                            "disabled"
                            if is_disabled
                            else ("chat" if is_chat else "fallback")
                        )
                        group_candidates[(grp_key, target)][cand_tier].append(win_obj)
                        if grp_key == "google" or is_chat:
                            top_candidates[target][cand_tier].append(win_obj)
                        parsed_any = True

            for (gk, tgt), tiers in group_candidates.items():
                if tiers["chat"]:
                    groups_out[gk][tgt] = dict(
                        min(tiers["chat"], key=lambda x: x["remaining_pct"])
                    )
                elif tiers["fallback"]:
                    groups_out[gk][tgt] = dict(
                        min(tiers["fallback"], key=lambda x: x["remaining_pct"])
                    )
                elif tiers["disabled"]:
                    groups_out[gk][tgt] = dict(
                        min(tiers["disabled"], key=lambda x: x["remaining_pct"])
                    )

            for tgt, tiers in top_candidates.items():
                if tiers["chat"]:
                    active[tgt] = dict(min(tiers["chat"], key=lambda x: x["remaining_pct"]))
                elif tiers["fallback"]:
                    active[tgt] = dict(
                        min(tiers["fallback"], key=lambda x: x["remaining_pct"])
                    )
                elif tiers["disabled"]:
                    active[tgt] = dict(
                        min(tiers["disabled"], key=lambda x: x["remaining_pct"])
                    )
            if parsed_any:
                active["groups"] = {
                    k: v for k, v in groups_out.items() if len(v) > 1
                }
        elif token and provider in ("kiro", "kiro-import"):
            auth_method = str(
                pd.get("authMethod") or pd.get("auth_method") or ""
            ).strip().lower()
            profile_arn = str(pd.get("profileArn") or pd.get("profile_arn") or "").strip()
            kiro_headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "x-amz-user-agent": "aws-sdk-js/1.0.0 KiroIDE",
                "user-agent": "aws-sdk-js/1.0.0 KiroIDE",
            }
            if auth_method == "external_idp":
                kiro_headers["TokenType"] = "EXTERNAL_IDP"
            elif auth_method == "api_key":
                kiro_headers["tokentype"] = "API_KEY"
            data = None
            resp = httpx.get(
                "https://codewhisperer.us-east-1.amazonaws.com/getUsageLimits?isEmailRequired=true&origin=AI_EDITOR&resourceType=AGENTIC_REQUEST",
                headers=kiro_headers,
                timeout=4.5,
            )
            if resp.status_code == 200:
                data = resp.json()
            elif profile_arn:
                resp2 = httpx.post(
                    "https://codewhisperer.us-east-1.amazonaws.com",
                    headers={
                        **kiro_headers,
                        "Content-Type": "application/x-amz-json-1.0",
                        "x-amz-target": "AmazonCodeWhispererService.GetUsageLimits",
                    },
                    json={
                        "origin": "AI_EDITOR",
                        "profileArn": profile_arn,
                        "resourceType": "AGENTIC_REQUEST",
                    },
                    timeout=4.5,
                )
                if resp2.status_code == 200:
                    data = resp2.json()
            if not isinstance(data, dict):
                q_url = "https://q.us-east-1.amazonaws.com/getUsageLimits?origin=AI_EDITOR&resourceType=AGENTIC_REQUEST"
                if profile_arn:
                    q_url += f"&profileArn={_url_quote(profile_arn, safe='')}"
                resp3 = httpx.get(
                    q_url,
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                    timeout=4.5,
                )
                if resp3.status_code == 200:
                    data = resp3.json()
            if isinstance(data, dict):
                detected_plan = _normalize_oauth_tier(provider, None, conn, data) or detected_plan
                top_reset = data.get("nextDateReset") or data.get("resetDate")
                for pos, item in enumerate(data.get("usageBreakdownList") or []):
                    if not isinstance(item, dict):
                        continue
                    used = float(
                        item.get("currentUsageWithPrecision")
                        if item.get("currentUsageWithPrecision") is not None
                        else (item.get("currentUsage") or 0)
                    )
                    total = float(
                        item.get("usageLimitWithPrecision")
                        if item.get("usageLimitWithPrecision") is not None
                        else (item.get("usageLimit") or 0)
                    )
                    reset_val = item.get("nextDateReset") or item.get("resetDate") or top_reset
                    ft = (
                        item.get("freeTrialInfo")
                        if isinstance(item.get("freeTrialInfo"), dict)
                        else {}
                    )
                    ft_total = float(
                        ft.get("usageLimitWithPrecision")
                        if ft.get("usageLimitWithPrecision") is not None
                        else (ft.get("usageLimit") or 0)
                    )
                    ft_used = float(
                        ft.get("currentUsageWithPrecision")
                        if ft.get("currentUsageWithPrecision") is not None
                        else (ft.get("currentUsage") or 0)
                    )
                    if (
                        ft_total > 0
                        and str(ft.get("freeTrialStatus") or "").upper() != "EXPIRED"
                    ):
                        if total <= 0:
                            used, total = ft_used, ft_total
                            reset_val = ft.get("freeTrialExpiry") or reset_val
                        else:
                            ft_rem = 100.0 * max(0.0, ft_total - ft_used) / ft_total
                            active["five_hour"] = _make_window_obj(
                                "5h",
                                ft_rem,
                                reset_val=ft.get("freeTrialExpiry") or reset_val,
                                used=ft_used,
                                total=ft_total,
                            )
                    hint = str(item).lower()
                    target = (
                        "weekly"
                        if any(x in hint for x in ("week", "7d", "month"))
                        else (
                            "five_hour"
                            if any(x in hint for x in ("five", "5h"))
                            else (
                                "weekly"
                                if "five_hour" in active
                                else ("five_hour" if pos == 0 else "weekly")
                            )
                        )
                    )
                    remaining = 100.0 * max(0.0, total - used) / total if total > 0 else 0.0
                    active[target] = _make_window_obj(
                        "7d" if target == "weekly" else "5h",
                        remaining,
                        reset_val=reset_val,
                        used=used,
                        total=total,
                    )
        elif token and provider == "grok-cli":
            acc_claims = _decode_jwt_claims(token)
            email = str(
                conn.get("email") or pd.get("email") or acc_claims.get("email") or ""
            ).strip()
            user_id = str(
                pd.get("userId") or pd.get("user_id") or acc_claims.get("sub") or ""
            ).strip()
            grok_headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "User-Agent": _GROK_CLI_USER_AGENT,
                "x-xai-token-auth": "xai-grok-cli",
                "x-grok-client-identifier": "grok-shell",
                "x-grok-client-version": _GROK_CLI_VERSION,
                "x-grok-client-mode": "headless",
            }
            if email:
                grok_headers["x-email"] = email
            if user_id:
                grok_headers["x-userid"] = user_id
            resp = httpx.get(
                "https://cli-chat-proxy.grok.com/v1/billing?format=credits",
                headers=grok_headers,
                timeout=4.5,
            )
            data = resp.json() if resp.status_code == 200 else {}
            if isinstance(data, dict):
                cfg = data.get("config") if isinstance(data.get("config"), dict) else data
                detected_plan = _normalize_oauth_tier(provider, None, conn, data) or detected_plan
                cur_period = (
                    cfg.get("currentPeriod")
                    if isinstance(cfg.get("currentPeriod"), dict)
                    else (
                        data.get("currentPeriod")
                        if isinstance(data.get("currentPeriod"), dict)
                        else {}
                    )
                )
                reset_val = (
                    cfg.get("billingPeriodEnd")
                    or cfg.get("billing_period_end")
                    or data.get("billingPeriodEnd")
                    or data.get("billing_period_end")
                    or cur_period.get("end")
                    or cfg.get("resetAt")
                    or cfg.get("resetsAt")
                    or cfg.get("periodEnd")
                )
                m_lim = _unbox_val(
                    cfg.get("monthlyLimit")
                    if cfg.get("monthlyLimit") is not None
                    else cfg.get("monthly_limit")
                )
                m_used = _unbox_val(
                    cfg.get("includedUsed")
                    if cfg.get("includedUsed") is not None
                    else (
                        cfg.get("included_used")
                        if cfg.get("included_used") is not None
                        else cfg.get("totalUsed")
                    )
                )
                pct_used = _unbox_val(
                    cfg.get("creditUsagePercent")
                    if cfg.get("creditUsagePercent") is not None
                    else (
                        cfg.get("credit_usage_percent")
                        if cfg.get("credit_usage_percent") is not None
                        else data.get("creditUsagePercent")
                    )
                )
                if m_lim is not None and float(m_lim or 0) > 0:
                    total_v = float(m_lim)
                    used_v = float(m_used or 0)
                    rem_pct = 100.0 * max(0.0, total_v - used_v) / total_v
                    active["weekly"] = _make_window_obj(
                        "7d", rem_pct, reset_val=reset_val, used=used_v, total=total_v
                    )
                elif pct_used is not None:
                    active["weekly"] = _make_window_obj(
                        "7d", 100.0 - float(pct_used or 0), reset_val=reset_val
                    )
                else:
                    for sub_cand in (
                        data.get("credits"),
                        data.get("creditBalance"),
                        data.get("usage"),
                        cfg.get("credits"),
                        cfg.get("includedCredits"),
                        cfg.get("subscriptionCredits"),
                    ):
                        if not isinstance(sub_cand, dict):
                            continue
                        tot = _unbox_val(
                            sub_cand.get("total")
                            or sub_cand.get("limit")
                            or sub_cand.get("cap")
                            or sub_cand.get("allocation")
                            or sub_cand.get("amount")
                        )
                        usd = _unbox_val(
                            sub_cand.get("used")
                            or sub_cand.get("spent")
                            or sub_cand.get("consumed")
                        )
                        rem = _unbox_val(
                            sub_cand.get("remaining")
                            or sub_cand.get("balance")
                            or sub_cand.get("left")
                        )
                        if tot is not None and float(tot or 0) > 0:
                            tot_f = float(tot)
                            usd_f = (
                                float(usd)
                                if usd is not None
                                else max(0.0, tot_f - float(rem or 0))
                            )
                            active["weekly"] = _make_window_obj(
                                "7d",
                                100.0 * max(0.0, tot_f - usd_f) / tot_f,
                                reset_val=sub_cand.get("resetAt")
                                or sub_cand.get("resetsAt")
                                or reset_val,
                                used=usd_f,
                                total=tot_f,
                            )
                            break
                od_cap = _unbox_val(
                    cfg.get("onDemandCap")
                    if cfg.get("onDemandCap") is not None
                    else cfg.get("on_demand_cap")
                )
                od_used = _unbox_val(
                    cfg.get("onDemandUsed")
                    if cfg.get("onDemandUsed") is not None
                    else cfg.get("on_demand_used")
                )
                if od_cap is not None and float(od_cap or 0) > 0:
                    cap_f = float(od_cap)
                    used_f = float(od_used or 0)
                    active["five_hour"] = _make_window_obj(
                        "5h",
                        100.0 * max(0.0, cap_f - used_f) / cap_f,
                        reset_val=reset_val,
                        used=used_f,
                        total=cap_f,
                    )
        elif token and provider == "cursor":
            clean_token = token.split("::", 1)[1] if "::" in token else token
            cursor_headers = {
                "Authorization": f"Bearer {clean_token}",
                "connect-protocol-version": "1",
                "Content-Type": "application/json",
                "User-Agent": "connect-es/1.6.1",
            }
            resp = httpx.post(
                "https://api2.cursor.sh/aiserver.v1.DashboardService/GetCurrentPeriodUsage",
                headers=cursor_headers,
                json={},
                timeout=4.5,
            )
            data = resp.json() if resp.status_code == 200 else {}
            if not isinstance(data, dict) or not (
                data.get("planUsage") or data.get("spendLimitUsage")
            ):
                user_id = str(pd.get("userId") or pd.get("user_id") or "").strip()
                cookie_val = (
                    token
                    if "::" in token
                    else (f"{user_id}::{token}" if user_id else token)
                )
                resp_w = httpx.post(
                    "https://cursor.com/api/dashboard/get-current-period-usage",
                    headers={
                        "Cookie": f"WorkosCursorSessionToken={cookie_val}",
                        "Content-Type": "application/json",
                        "Origin": "https://cursor.com",
                        "Referer": "https://cursor.com/dashboard/spending",
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    },
                    json={},
                    timeout=4.5,
                )
                if resp_w.status_code == 200 and isinstance(resp_w.json(), dict):
                    data = resp_w.json()
            if isinstance(data, dict):
                detected_plan = _normalize_oauth_tier(provider, None, conn, data) or detected_plan
                reset_val = data.get("billingCycleEnd")
                usage = (
                    data.get("planUsage") if isinstance(data.get("planUsage"), dict) else {}
                )
                if usage:
                    total = float(usage.get("limit") or 0)
                    used = float(
                        usage.get("includedSpend")
                        if usage.get("includedSpend") is not None
                        else (usage.get("totalSpend") or 0)
                    )
                    rem = (
                        float(usage.get("remaining"))
                        if usage.get("remaining") is not None
                        else max(0.0, total - used)
                    )
                    if total > 0:
                        rem_pct = 100.0 * max(0.0, rem) / total
                        active["weekly"] = _make_window_obj(
                            "7d",
                            rem_pct,
                            reset_val=reset_val,
                            used=max(0.0, total - rem),
                            total=total,
                        )
                    elif usage.get("totalPercentUsed") is not None:
                        active["weekly"] = _make_window_obj(
                            "7d", 100.0 - float(usage["totalPercentUsed"]), reset_val=reset_val
                        )
                spend = (
                    data.get("spendLimitUsage")
                    if isinstance(data.get("spendLimitUsage"), dict)
                    else {}
                )
                if spend:
                    s_lim = float(
                        spend.get("individualLimit") or spend.get("pooledLimit") or 0
                    )
                    s_used = float(
                        spend.get("individualUsed") or spend.get("pooledUsed") or 0
                    )
                    if s_lim > 0:
                        target_k = "five_hour" if "weekly" in active else "weekly"
                        active[target_k] = _make_window_obj(
                            "5h" if target_k == "five_hour" else "7d",
                            100.0 * max(0.0, s_lim - s_used) / s_lim,
                            reset_val=reset_val,
                            used=s_used,
                            total=s_lim,
                        )
                if not detected_plan:
                    try:
                        p_resp = httpx.post(
                            "https://api2.cursor.sh/aiserver.v1.DashboardService/GetPlanInfo",
                            headers=cursor_headers,
                            json={},
                            timeout=3.5,
                        )
                        if p_resp.status_code == 200 and isinstance(p_resp.json(), dict):
                            detected_plan = (
                                _normalize_oauth_tier(provider, None, conn, p_resp.json())
                                or detected_plan
                            )
                    except Exception:
                        pass
        elif token and provider == "github":
            gh_resp = httpx.get(
                "https://api.github.com/copilot_internal/user",
                headers={
                    "Authorization": f"token {token}",
                    "Accept": "application/json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "GitHubCopilotChat/0.26.7",
                    "Editor-Version": "vscode/1.100.0",
                    "Editor-Plugin-Version": "copilot-chat/0.26.7",
                },
                timeout=4.5,
            )
            data = gh_resp.json() if gh_resp.status_code == 200 else {}
            if isinstance(data, dict):
                detected_plan = _normalize_oauth_tier(provider, None, conn, data) or detected_plan
                reset_val = (
                    data.get("quota_reset_date")
                    or data.get("quotaResetDate")
                    or data.get("limited_user_reset_date")
                    or data.get("limitedUserResetDate")
                )
                snaps = (
                    data.get("quota_snapshots")
                    if isinstance(data.get("quota_snapshots"), dict)
                    else {}
                )
                for snap_key, target, label in (
                    ("premium_interactions", "weekly", "7d"),
                    ("chat", "five_hour", "5h"),
                ):
                    s_obj = snaps.get(snap_key)
                    if isinstance(s_obj, dict) and s_obj.get("unlimited") is not True:
                        tot = float(s_obj.get("total") or s_obj.get("entitlement") or 0)
                        rem = s_obj.get("remaining")
                        usd = s_obj.get("used")
                        pct_rem = s_obj.get(
                            "percent_remaining", s_obj.get("percentRemaining")
                        )
                        if tot > 0 and rem is not None:
                            rem_f = float(rem)
                            active[target] = _make_window_obj(
                                label,
                                100.0 * max(0.0, rem_f) / tot,
                                reset_val=reset_val,
                                used=max(0.0, tot - rem_f),
                                total=tot,
                            )
                        elif pct_rem is not None:
                            active[target] = _make_window_obj(
                                label,
                                float(pct_rem),
                                reset_val=reset_val,
                                used=usd,
                                total=tot if tot > 0 else None,
                            )
                if not active and (
                    isinstance(data.get("monthly_quotas"), dict)
                    or isinstance(data.get("limited_user_quotas"), dict)
                ):
                    mq = (
                        data.get("monthly_quotas")
                        if isinstance(data.get("monthly_quotas"), dict)
                        else {}
                    )
                    uq = (
                        data.get("limited_user_quotas")
                        if isinstance(data.get("limited_user_quotas"), dict)
                        else {}
                    )
                    for q_key, target, label in (
                        ("premium_interactions", "weekly", "7d"),
                        ("chat", "five_hour", "5h"),
                    ):
                        tot = float(mq.get(q_key) or 0)
                        usd = float(uq.get(q_key) or 0)
                        if tot > 0:
                            active[target] = _make_window_obj(
                                label,
                                100.0 * max(0.0, tot - usd) / tot,
                                reset_val=reset_val,
                                used=usd,
                                total=tot,
                            )
        elif token and provider in ("kimi", "kimi-coding"):
            kimi_headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "X-Msh-Platform": "bsl-router",
                "X-Msh-Version": "2.1.2",
                "X-Msh-Device-Model": "windows x64",
                "X-Msh-Device-Id": str(pd.get("deviceId") or "kimi-usage"),
            }
            data = httpx.get(
                "https://api.kimi.com/coding/v1/usages", headers=kimi_headers, timeout=4.5
            ).json()
            if isinstance(data, dict):
                detected_plan = _normalize_oauth_tier(provider, None, conn, data) or detected_plan
                u_obj = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                u_lim = float(u_obj.get("limit") or u_obj.get("Limit") or 0)
                if u_lim > 0:
                    u_used = float(u_obj.get("used") or u_obj.get("Used") or 0)
                    u_rem = float(
                        u_obj.get("remaining")
                        or u_obj.get("Remaining")
                        or max(0.0, u_lim - u_used)
                    )
                    u_rst = (
                        u_obj.get("resetTime")
                        or u_obj.get("ResetTime")
                        or u_obj.get("reset_at")
                        or u_obj.get("resetAt")
                    )
                    active["weekly"] = _make_window_obj(
                        "7d",
                        100.0 * max(0.0, u_rem) / u_lim,
                        reset_val=u_rst,
                        used=u_used,
                        total=u_lim,
                    )
                for lim_item in data.get("limits") or []:
                    if isinstance(lim_item, dict) and isinstance(lim_item.get("detail"), dict):
                        det = lim_item["detail"]
                        d_lim = float(det.get("limit") or det.get("Limit") or 0)
                        if d_lim > 0:
                            d_rem = float(det.get("remaining") or det.get("Remaining") or 0)
                            d_rst = (
                                det.get("resetTime")
                                or det.get("reset_at")
                                or det.get("resetAt")
                            )
                            active["five_hour"] = _make_window_obj(
                                "5h",
                                100.0 * max(0.0, d_rem) / d_lim,
                                reset_val=d_rst,
                                used=max(0.0, d_lim - d_rem),
                                total=d_lim,
                            )
                            break
                if not active:
                    windows = data.get("usages") or data.get("data") or data
                    if isinstance(windows, dict):
                        windows = windows.get("items") or windows.get("windows") or [windows]
                    for pos, item in enumerate(windows if isinstance(windows, list) else []):
                        if not isinstance(item, dict):
                            continue
                        hint = str(item).lower()
                        target = (
                            "weekly"
                            if any(x in hint for x in ("week", "7d"))
                            else (
                                "five_hour"
                                if any(x in hint for x in ("five", "5h"))
                                else ("five_hour" if pos == 0 else "weekly")
                            )
                        )
                        remaining = item.get("remaining_pct", item.get("remainingPercent"))
                        total = item.get("limit", item.get("total"))
                        used = item.get("used", item.get("usage"))
                        if (
                            remaining is None
                            and total is not None
                            and used is not None
                            and float(total) > 0
                        ):
                            remaining = (
                                100.0 * max(0.0, float(total) - float(used)) / float(total)
                            )
                        if remaining is not None:
                            active[target] = _make_window_obj(
                                "7d" if target == "weekly" else "5h",
                                float(remaining),
                                reset_val=item.get("reset_at")
                                or item.get("resetAt")
                                or item.get("nextResetTime"),
                                used=used,
                                total=total,
                            )
        if active.get("five_hour") or active.get("weekly"):
            active["source"] = "oauth_api"
            active["updated_at"] = time.time()
    except Exception as exc:
        probe_error = (
            "invalid_schema"
            if isinstance(exc, (ValueError, TypeError, KeyError))
            else "transport_error"
        )
    if detected_plan:
        active["plan"] = detected_plan
        if isinstance(conn, dict):
            conn.setdefault("provider_data", {})["plan_type"] = detected_plan
    result = _merge_oauth_windows(provider_id, conn_index, active)
    status = getattr(response, "status_code", None)
    if _quota_has_authoritative_window(result) and not probe_error and status in (None, 200):
        result.update(
            observed_at=result.get("updated_at", now), last_attempt_at=now, stale=False
        )
        last_good_map[key] = copy.deepcopy(result)
    else:
        category = probe_error or (
            "reauth_required"
            if status == 401
            else f"http_{status}"
            if status and status != 200
            else "empty_or_unsupported_schema"
        )
        result = _quota_failure(last_good or {}, category, status, conn)
        result["estimate"] = _quota_estimate(provider_id, conn_index)
    if detected_plan:
        result["plan"] = detected_plan
    probe_cache[key] = (now, result)
    return result


async def _ensure_and_probe_oauth_quota(
    provider_id: str, conn_index: int, conn: dict, prov_cfg: dict, force: bool = False
) -> dict:
    """Refresh using decrypted config credentials; never probe disabled accounts."""
    from app import oauth as oauth_mod

    blocked = _quota_blocked(provider_id, conn_index, conn, prov_cfg)
    if blocked:
        return _quota_failure({}, blocked, conn=conn)
    if oauth_mod._is_token_expired(conn.get("expires_at")) or not (
        conn.get("api_key") or conn.get("access_token")
    ):
        ensure_fn = _hook("ensure_fresh_token", ensure_fresh_token)
        try:
            token = await asyncio.wait_for(ensure_fn(provider_id, conn, prov_cfg), 12)
        except Exception:
            return _quota_failure({}, "refresh_failed", conn=conn)
        if not token or oauth_mod._is_token_expired(conn.get("expires_at")):
            return _quota_failure({}, "reauth_required", conn=conn)
        conn["api_key"] = token
    probe_fn = _hook("_probe_oauth_quota", _probe_oauth_quota)
    result = await asyncio.to_thread(probe_fn, provider_id, conn_index, conn, True)
    if conn.get("expires_at"):
        result["expires_at"] = conn["expires_at"]
    return result
