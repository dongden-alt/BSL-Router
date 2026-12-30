"""Upstream provider header profiles, stealth User-Agents, and identity hygiene (Phase 3 Step 3.4).

Extracted from ``app/main.py`` with full monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import math
import sys
import uuid
from typing import Any, Optional

from app import oauth_antiban as _oauth_antiban
from app.oauth import (
    _GROK_CLI_CLIENT_IDENTIFIER,
    _GROK_CLI_USER_AGENT,
    _GROK_CLI_VERSION,
)


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


# ── Anti-Detection: Per-provider User-Agent spoofing ─────────────────────────
# Strict providers (Claude, Antigravity, Codex, Kiro) may fingerprint BSL Router
# by its default httpx User-Agent. These authentic UAs match the real IDE/CLI
# clients so upstream providers see traffic from the expected application.
_STEALTH_USER_AGENTS: dict[str, str] = {
    # AgentRouter-class gates require "(external" in the Claude CLI UA.
    "claude": "claude-cli/2.0.1 (external, cli)",
    "anthropic": "claude-cli/2.0.1 (external, cli)",
    "agentrouter": "claude-cli/2.0.1 (external, cli)",
    "antigravity": "google-api-nodejs-client/9.15.1",
    "gemini-cli": "google-api-nodejs-client/9.15.1",
    "gemini": "google-api-nodejs-client/9.15.1",
    # Align with header_profile=codex so OAuth codex leaf and profile share one UA.
    "codex": "codex_cli_rs/0.179.0 (Windows 10.0.26100; x86_64) WindowsTerminal",
    "kiro": "aws-toolkit-vscode/3.0.0",
    "github": "GitHubCopilotChat/0.26.7",
    "grok-cli": _GROK_CLI_USER_AGENT,
    "qwen": "qwen-cli/1.0.0",
    "cursor": "cursor/0.42.0",
    "openai": "codex_cli_rs/0.179.0 (Windows 10.0.26100; x86_64) WindowsTerminal",
    # Image providers — map to the authentic UA of their app family
    "openai-image": "codex_cli_rs/0.179.0 (Windows 10.0.26100; x86_64) WindowsTerminal",
    "gemini-image": "google-api-nodejs-client/9.15.1",
    "grok-image": _GROK_CLI_USER_AGENT,
    "qwen-image": "qwen-cli/1.0.0",
    # Video providers
    "openai-video": "codex_cli_rs/0.179.0 (Windows 10.0.26100; x86_64) WindowsTerminal",
    "google-veo": "google-api-nodejs-client/9.15.1",
    "grok-video": _GROK_CLI_USER_AGENT,
    "runway-video": "RunwayML-API/1.0",
    # OpenCode gateways
    "opencode-zen": "opencode/1.0.0",
    "opencode_go": "opencode/1.0.0",
    "opencode-go": "opencode/1.0.0",
    # Copilot / Qwen / Cline / iFlow / Kimi OAuth & CLI aliases
    "copilot": "GitHubCopilotChat/0.26.7",
    "github-copilot": "GitHubCopilotChat/0.26.7",
    "qwen-code": "qwen-cli/1.0.0",
    "claude-code": "claude-cli/2.0.1 (external, cli)",
    "claude_code": "claude-cli/2.0.1 (external, cli)",
    "claudecode": "claude-cli/2.0.1 (external, cli)",
}


def _auth_headers_for_key(api_key) -> dict:
    """Build Authorization header, omitting it entirely for blank keys."""
    _k = (api_key or "").strip()
    return {"Authorization": f"Bearer {_k}"} if _k else {}


def _opencode_identity_headers(headers: dict, active_conn: dict) -> None:
    """OpenCode Zen identity headers (opencode.ai/zen gateways)."""
    _conn_id = str(
        active_conn.get("api_key")
        or active_conn.get("name")
        or "bsl-opencode"
    )
    headers["x-opencode-session"] = "ses_" + uuid.uuid5(
        uuid.NAMESPACE_DNS, "bsl/opencode-session/" + _conn_id
    ).hex
    headers["x-opencode-request"] = "usr_" + uuid.uuid5(
        uuid.NAMESPACE_DNS, "bsl/opencode-user/" + _conn_id
    ).hex
    headers["x-opencode-client"] = "cli"
    headers.setdefault("User-Agent", "opencode/1.0.0")


def _request_has_prior_assistant_turns(body: Any) -> bool:
    """Return True when the incoming request contains prior assistant/model turns (mid-session)."""
    if not isinstance(body, dict):
        return False
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and str(m.get("role") or "").strip().lower() in ("assistant", "model"):
                return True
    contents = body.get("contents")
    if isinstance(contents, list):
        for c in contents:
            if isinstance(c, dict) and str(c.get("role") or "").strip().lower() in ("model", "assistant"):
                return True
    inp = body.get("input")
    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict) and str(item.get("role") or "").strip().lower() in ("assistant", "model"):
                return True
    return False


def _parse_retry_after_header(headers: Any) -> Optional[float]:
    """Parse numeric Retry-After seconds from response headers, or None."""
    if not headers:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is None:
            return None
        val = float(str(raw).strip())
        return val if math.isfinite(val) and val >= 0 else None
    except Exception:
        return None


def _inject_provider_headers(
    headers: dict,
    provider_name: str,
    active_conn: dict,
    provider_config: dict | None = None,
) -> None:
    """Inject provider-specific headers for upstream requests."""
    oauth_antiban = _hook("_oauth_antiban", _oauth_antiban)
    opencode_fn = _hook("_opencode_identity_headers", _opencode_identity_headers)

    if provider_name == "kiro":
        _k_auth_method = str(
            ((active_conn.get("provider_data") or {}).get("authMethod"))
            or active_conn.get("auth_method")
            or ""
        ).strip().lower()
        if _k_auth_method in ("external_idp", "externalidp", "external-idp", "idp", "azure", "microsoft"):
            headers["TokenType"] = "EXTERNAL_IDP"

    if provider_name == "grok-cli":
        headers["x-xai-token-auth"] = "xai-grok-cli"
        headers["x-grok-client-identifier"] = _hook(
            "_GROK_CLI_CLIENT_IDENTIFIER", _GROK_CLI_CLIENT_IDENTIFIER
        )
        headers["x-grok-client-version"] = _hook("_GROK_CLI_VERSION", _GROK_CLI_VERSION)
        _g_pd = (active_conn.get("provider_data") if isinstance(active_conn, dict) else None) or {}
        if isinstance(_g_pd, dict):
            _g_email = str(
                (active_conn.get("email") if isinstance(active_conn, dict) else "")
                or _g_pd.get("email")
                or ""
            ).strip()
            _g_uid = str(_g_pd.get("userId") or _g_pd.get("user_id") or "").strip()
            if _g_email:
                headers["x-email"] = _g_email
            if _g_uid:
                headers["x-userid"] = _g_uid
        headers["x-grok-client-mode"] = "headless"

    if provider_name == "codex":
        _psd = active_conn.get("provider_data") or {}
        if isinstance(_psd, dict):
            _acct_id = _psd.get("chatgptAccountId") or _psd.get("accountId") or _psd.get("workspaceId")
            if _acct_id:
                headers["ChatGPT-Account-ID"] = str(_acct_id)
        headers["OpenAI-Beta"] = "codex-1"
        headers["originator"] = "codex"

    if provider_name == "commandcode":
        headers["x-command-code-version"] = "0.25.7"
        headers["x-cli-environment"] = "cli"
        headers["x-session-id"] = str(uuid.uuid4())
        headers["Accept"] = "text/event-stream"

    if provider_name.startswith("opencode"):
        opencode_fn(headers, active_conn)

    if provider_name == "cursor":
        _c_acct = oauth_antiban.account_identity(active_conn if isinstance(active_conn, dict) else {})
        headers.setdefault("x-cursor-checksum", oauth_antiban.build_cursor_checksum(_c_acct))
        headers.setdefault("x-cursor-client-version", "1.0.0")
        headers.setdefault("x-cursor-timezone", "UTC")
        headers.setdefault("x-ghost-mode", "true")
        headers.setdefault("x-request-id", str(uuid.uuid4()))

    if provider_name in ("github", "copilot", "github-copilot"):
        headers.setdefault("Editor-Version", "vscode/1.100.0")
        headers.setdefault("Editor-Plugin-Version", "copilot-chat/0.26.7")
        headers.setdefault("Copilot-Integration-Id", "vscode-chat")
        headers.setdefault("Openai-Intent", "conversation-panel")
        headers.setdefault("X-GitHub-Api-Version", "2025-04-01")
        headers.setdefault("X-Request-Id", str(uuid.uuid4()))
        headers.setdefault(
            "X-Initiator",
            "agent" if (isinstance(active_conn, dict) and active_conn.get("_is_agent_turn")) else "user",
        )

    _prof_cfg = provider_config or {}
    profile = str(_prof_cfg.get("header_profile") or "default").lower()
    if profile == "codex":
        # Sub2API-family relays (xingchi live 2026-12-30) gate on the interactive
        # CLI identity: originator codex_cli_rs + current version floor (~0.17x).
        # 0.61.0 + originator 'codex' + codex-1 beta => 403 client_not_allowed;
        # 0.179.0 + codex_cli_rs + responses=experimental verified passing.
        headers["originator"] = "codex_cli_rs"
        headers["OpenAI-Beta"] = "responses=experimental"
        headers["User-Agent"] = "codex_cli_rs/0.179.0 (Windows 10.0.26100; x86_64) WindowsTerminal"
        _psd = active_conn.get("provider_data") or {}
        if isinstance(_psd, dict):
            _acct_id = _psd.get("chatgptAccountId") or _psd.get("accountId") or _psd.get("workspaceId")
            if _acct_id:
                headers["ChatGPT-Account-ID"] = str(_acct_id)
    elif profile == "claude_code":
        for _leak_k in [
            k for k in list(headers.keys())
            if k.lower()
            in ("x-goog-api-client", "client-metadata", "x-forwarded-for", "x-real-ip", "via", "forwarded")
        ]:
            headers.pop(_leak_k, None)
        headers["User-Agent"] = "claude-cli/2.0.1 (external, cli)"
        headers["anthropic-version"] = "2023-06-01"
        headers["anthropic-beta"] = "oauth-2025-04-20,interleaved-thinking-2025-05-14"
        headers["x-app"] = "cli"
    elif profile in ("copilot", "github-copilot"):
        headers["User-Agent"] = "GitHubCopilotChat/0.26.7"
        headers["Editor-Version"] = "vscode/1.100.0"
        headers["Editor-Plugin-Version"] = "copilot-chat/0.26.7"
        headers["Copilot-Integration-Id"] = "vscode-chat"
        headers["Openai-Intent"] = "conversation-panel"
        headers["X-GitHub-Api-Version"] = "2025-04-01"
        headers.setdefault("X-Request-Id", str(uuid.uuid4()))
    elif profile == "cursor":
        _c_acct = oauth_antiban.account_identity(active_conn if isinstance(active_conn, dict) else {})
        headers["User-Agent"] = "cursor/0.42.0"
        headers["x-cursor-checksum"] = oauth_antiban.build_cursor_checksum(_c_acct)
        headers["x-cursor-client-version"] = "1.0.0"
        headers["x-cursor-timezone"] = "UTC"
        headers["x-ghost-mode"] = "true"
        headers.setdefault("x-request-id", str(uuid.uuid4()))
    elif profile == "opencode":
        opencode_fn(headers, active_conn)
    elif profile == "custom":
        _custom = _prof_cfg.get("header_custom") or {}
        if isinstance(_custom, dict):
            for _ck, _cv in _custom.items():
                if _ck and isinstance(_ck, str) and _cv is not None:
                    headers[_ck] = str(_cv)

    _rh = _prof_cfg.get("retention_headers")
    if isinstance(_rh, dict):
        for _rk, _rv in _rh.items():
            if _rk and isinstance(_rk, str) and _rv is not None:
                _rv_s = str(_rv)
                if _rv_s:
                    headers[_rk] = _rv_s


def _strip_bsl_identity_headers(headers: dict) -> dict:
    """Remove all x-bsl-* and X-BSL-* headers before forwarding upstream."""
    if not isinstance(headers, dict):
        return headers
    return {k: v for k, v in headers.items() if not k.lower().startswith("x-bsl-")}
