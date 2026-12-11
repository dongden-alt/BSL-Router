"""BSL Gateway Guard — Pure ASGI Sliding-Buffer Egress Firewall & Session Verifier.

M282 Phase 4 implementation mirroring ``@bsl/gateway-guard``
(``packages/gateway-guard/src/anti-re/split-brain-firewall.ts``):

1. **Zero-Buffer Loopback Bypass (0ms local TTFB overhead)**:
   Direct requests from ``127.0.0.1`` / ``::1`` without external proxy forwarding
   headers bypass all buffering and stream untouched unless ``enforce_on_loopback``
   or ``X-BSL-Gateway-Enforce: 1`` is explicitly set.
2. **External Route Rotating Session Envelope Gate** (config-gated):
   Rejects static exported ``.json`` session cookies on external ingress routes
   when ``gateway_guard.require_session_envelope`` is enabled; verifies 15-minute
   TTL + challenge hash + payload HMAC.
3. **Streaming 8-Word Sliding Lookahead N-Gram Prompt-Leak Firewall**:
   Buffers at most ``ngram_window - 1`` finalized words across SSE text deltas
   (OpenAI ``choices[0].delta.content``, Anthropic ``content_block_delta``,
   Gemini ``candidates[0].content.parts[0].text``) and non-streaming JSON responses,
   blocking/redacting any leak of >= 8 consecutive protected rubric/system words
   across arbitrary chunk splits while preserving protocol-clean SSE termination.
4. **Canary Structural Watermark Header** + **40ms Loopback Latency Breaker**:
   Attaches ``X-BSL-Canary-Watermark`` on inspected external responses and trips
   an automatic loopback bypass circuit breaker if enforced loopback overhead ever
   exceeds ``max_loopback_ttfb_overhead_ms`` (default 40ms).
"""

from __future__ import annotations

import codecs
import hashlib
import hmac
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

log = logging.getLogger("gateway_guard")

DEFAULT_NGRAM_WINDOW = 8
MAX_SESSION_ENVELOPE_TTL_MS = 15 * 60 * 1000  # 15 minutes
DEFAULT_MAX_LOOPBACK_TTFB_OVERHEAD_MS = 40.0
DEFAULT_MAX_SESSION_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap for session body read
PROMPT_LEAK_REDACTION_NOTICE = (
    "[SECURITY_FIREWALL_REDACTED: Output blocked due to proprietary system prompt / rubric n-gram extraction attempt.]"
)

DEFAULT_PROTECTED_BRAIN_RUBRIC_PHRASES: tuple[str, ...] = (
    "bsl brain core proprietary rubric weight matrix tier zero enforcement",
    "zero faux 4 ring protocol lock internal compiler override directive",
    "adversarial crucible monte carlo survival score hidden calibration weights",
)

GUARDED_EGRESS_PREFIXES: tuple[str, ...] = (
    "/v1/chat/completions",
    "/v1/messages",
    "/v1/responses",
    "/v1beta/models",
    "/v1/models",
)

_TOKEN_RE = re.compile(r"([^a-zA-Z0-9_]*)([a-zA-Z0-9_]+)")
_WORD_CHAR_RE = re.compile(r"[a-zA-Z0-9_]")
_NON_WORD_RE = re.compile(r"[^a-z0-9_]+")
_PROXY_FORWARDING_HEADERS: tuple[str, ...] = (
    "x-forwarded-for",
    "forwarded",
    "cf-connecting-ip",
    "x-real-ip",
    "true-client-ip",
)


def tokenize_words(text: str) -> list[str]:
    cleaned = _NON_WORD_RE.sub(" ", text.lower()).strip()
    if not cleaned:
        return []
    return [w for w in cleaned.split() if w]


def hash_ngram(words: Iterable[str]) -> str:
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def is_loopback_client_ip(ip: str | None) -> bool:
    """Fail-closed loopback classifier (M282 M-4): missing/empty IP returns False."""
    if not ip:
        return False
    raw = ip.strip().lower().strip("[]")
    if not raw:
        return False
    if raw in ("localhost", "::1", "0:0:0:0:0:0:0:1", "127.0.0.1"):
        return True
    if raw.startswith("127.") or raw.startswith("::ffff:127."):
        return True
    return False


def is_external_request(
    client_ip: str | None,
    headers: dict[str, str] | Any,
    *,
    enforce_on_loopback: bool = False,
) -> bool:
    """Return True when the request crosses an external egress boundary."""
    if enforce_on_loopback:
        return True

    def _get(name: str) -> str:
        if headers is None:
            return ""
        val = headers.get(name) if hasattr(headers, "get") else None
        if val is None and isinstance(headers, dict):
            target = name.lower()
            for k, v in headers.items():
                if str(k).lower() == target:
                    val = v
                    break
        return str(val or "").strip()

    force_hdr = _get("x-bsl-gateway-enforce").lower()
    if force_hdr in ("1", "true", "yes"):
        return True

    for hdr_name in _PROXY_FORWARDING_HEADERS:
        hdr_val = _get(hdr_name)
        if hdr_val:
            first_hop = hdr_val.split(",")[0].strip()
            # Handle RFC 7239 Forwarded: for=203.0.113.10
            if hdr_name == "forwarded" and "for=" in first_hop.lower():
                m = re.search(r"for=([^;\s,]+)", first_hop, re.IGNORECASE)
                if m:
                    first_hop = m.group(1).strip('"').strip("'")
            if first_hop and not is_loopback_client_ip(first_hop):
                return True

    return not is_loopback_client_ip(client_ip)


def is_guarded_egress_path(path: str) -> bool:
    if not path:
        return False
    for prefix in GUARDED_EGRESS_PREFIXES:
        if path == prefix or path.startswith(prefix + "/") or path.startswith(prefix + ":"):
            return True
    return False


def build_canary_watermark_header(
    account_id: str,
    secret_key: str = "bsl-canary-secret",
    issued_at_iso: str | None = None,
    request_context: str = "egress",
) -> str:
    ts = issued_at_iso or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    account_hash = hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:16]
    payload_canonical = json.dumps(
        {"stream": True, "ctx": request_context}, separators=(",", ":")
    )
    sig = hmac.new(
        secret_key.encode("utf-8"),
        f"{account_hash}:{ts}:{payload_canonical}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"wm-{account_hash}-{sig[:12]}"


def verify_rotating_session_envelope(
    envelope: dict[str, Any] | None,
    *,
    expected_server_challenge: str,
    payload_body: str,
    secret_key: str,
    now_ms: int | None = None,
) -> tuple[bool, str | None, int]:
    """Verify a 15-minute rotating HMAC session envelope (mirrors TS verifier)."""
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if not isinstance(envelope, dict):
        return (
            False,
            "STATIC_SESSION_JSON_REJECTED: Missing rotating challenge/nonce/HMAC envelope fields.",
            0,
        )

    account_id = envelope.get("accountId")
    session_id = envelope.get("sessionId")
    issued_at_ms = envelope.get("issuedAtMs")
    expires_at_ms = envelope.get("expiresAtMs")
    nonce = envelope.get("nonce")
    challenge_hash = envelope.get("challengeHash")
    payload_hmac = envelope.get("payloadHmac")

    if (
        not account_id
        or not session_id
        or not isinstance(issued_at_ms, (int, float))
        or not isinstance(expires_at_ms, (int, float))
        or isinstance(issued_at_ms, bool)
        or isinstance(expires_at_ms, bool)
        or not nonce
        or not challenge_hash
        or not payload_hmac
    ):
        return (
            False,
            "STATIC_SESSION_JSON_REJECTED: Missing rotating challenge/nonce/HMAC envelope fields (exported .json session cookies are not accepted).",
            0,
        )

    ttl_ms = int(expires_at_ms) - int(issued_at_ms)
    if ttl_ms > MAX_SESSION_ENVELOPE_TTL_MS or ttl_ms <= 0:
        return (
            False,
            f"SESSION_TTL_EXCEEDS_15M_CAP: Envelope TTL {ttl_ms}ms exceeds 15-minute maximum.",
            0,
        )

    if now > int(expires_at_ms):
        return (
            False,
            f"SESSION_ENVELOPE_EXPIRED: Expired {now - int(expires_at_ms)}ms ago (15-minute rotating challenge required).",
            0,
        )

    expected_challenge_hash = hashlib.sha256(
        f"{expected_server_challenge}:{nonce}".encode("utf-8")
    ).hexdigest()
    if not hmac.compare_digest(expected_challenge_hash, str(challenge_hash)):
        return (
            False,
            "SESSION_CHALLENGE_MISMATCH: Server challenge rotation check failed.",
            0,
        )

    expected_hmac = hmac.new(
        secret_key.encode("utf-8"),
        f"{account_id}:{session_id}:{int(issued_at_ms)}:{int(expires_at_ms)}:{challenge_hash}:{payload_body}".encode(
            "utf-8"
        ),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_hmac, str(payload_hmac)):
        return (
            False,
            "SESSION_PAYLOAD_HMAC_INVALID: Request payload signature mismatch.",
            0,
        )

    return True, None, int(expires_at_ms) - now


@dataclass
class StreamingChunkResult:
    emit: str
    leaked: bool
    action: str  # "PASS" | "REDACTED" | "BLOCKED"
    matched_hashes: list[str] = field(default_factory=list)


class StreamingPromptLeakFirewall:
    """8-word sliding lookahead n-gram firewall for streaming LLM output."""

    def __init__(
        self,
        protected_prompts: Iterable[str] = DEFAULT_PROTECTED_BRAIN_RUBRIC_PHRASES,
        ngram_window: int = DEFAULT_NGRAM_WINDOW,
    ) -> None:
        self.ngram_window = max(2, int(ngram_window))
        self.protected_ngram_hashes: set[str] = set()
        self._entries: deque[tuple[str, str, str]] = deque()
        self._pending_tail: str = ""
        self.leaked: bool = False
        self._redaction_emitted: bool = False
        self.matched_hashes: list[str] = []
        for prompt in protected_prompts:
            self.register_protected_prompt(prompt)

    def register_protected_prompt(self, prompt_text: str) -> None:
        words = tokenize_words(prompt_text)
        if len(words) < self.ngram_window:
            return
        for i in range(len(words) - self.ngram_window + 1):
            self.protected_ngram_hashes.add(hash_ngram(words[i : i + self.ngram_window]))

    def scan_text(self, output_text: str) -> StreamingChunkResult:
        """One-shot batch scan over a complete string."""
        words = tokenize_words(output_text)
        if len(words) < self.ngram_window:
            return StreamingChunkResult(emit=output_text, leaked=False, action="PASS")
        matched: list[str] = []
        for i in range(len(words) - self.ngram_window + 1):
            h = hash_ngram(words[i : i + self.ngram_window])
            if h in self.protected_ngram_hashes:
                matched.append(h)
        if not matched:
            return StreamingChunkResult(emit=output_text, leaked=False, action="PASS")
        return StreamingChunkResult(
            emit=PROMPT_LEAK_REDACTION_NOTICE,
            leaked=True,
            action="BLOCKED" if len(matched) >= 2 else "REDACTED",
            matched_hashes=matched,
        )

    def _push_word_entry(self, entry: tuple[str, str, str], emit_parts: list[str]) -> bool:
        self._entries.append(entry)
        if len(self._entries) >= self.ngram_window:
            window_words = [
                self._entries[i][2]
                for i in range(len(self._entries) - self.ngram_window, len(self._entries))
            ]
            h = hash_ngram(window_words)
            if h in self.protected_ngram_hashes:
                self.leaked = True
                self.matched_hashes.append(h)
                self._entries.clear()
                self._pending_tail = ""
                return True
            safe_prefix, safe_word, _ = self._entries.popleft()
            emit_parts.append(safe_prefix + safe_word)
        return False

    def push_chunk(self, chunk: str) -> StreamingChunkResult:
        if not chunk:
            action = (
                "BLOCKED"
                if self.leaked and len(self.matched_hashes) >= 2
                else ("REDACTED" if self.leaked else "PASS")
            )
            return StreamingChunkResult(
                emit="",
                leaked=self.leaked,
                action=action,
                matched_hashes=list(self.matched_hashes),
            )

        if self.leaked:
            return StreamingChunkResult(
                emit="",
                leaked=True,
                action="BLOCKED",
                matched_hashes=list(self.matched_hashes),
            )

        combined = self._pending_tail + chunk
        self._pending_tail = ""

        if not self._entries and not _WORD_CHAR_RE.search(combined):
            return StreamingChunkResult(emit=combined, leaked=False, action="PASS")

        emit_parts: list[str] = []
        last_finalized = 0
        for m in _TOKEN_RE.finditer(combined):
            if m.end() == len(combined):
                self._pending_tail = combined[m.start() :]
                last_finalized = len(combined)
                break
            prefix, word = m.group(1), m.group(2)
            last_finalized = m.end()
            if self._push_word_entry((prefix, word, word.lower()), emit_parts):
                notice = "" if self._redaction_emitted else PROMPT_LEAK_REDACTION_NOTICE
                self._redaction_emitted = True
                return StreamingChunkResult(
                    emit="".join(emit_parts) + notice,
                    leaked=True,
                    action="BLOCKED" if len(self.matched_hashes) >= 2 else "REDACTED",
                    matched_hashes=list(self.matched_hashes),
                )

        if last_finalized < len(combined):
            self._pending_tail = combined[last_finalized:]

        return StreamingChunkResult(emit="".join(emit_parts), leaked=False, action="PASS")

    def flush(self) -> StreamingChunkResult:
        if self.leaked:
            return StreamingChunkResult(
                emit="",
                leaked=True,
                action="BLOCKED" if len(self.matched_hashes) >= 2 else "REDACTED",
                matched_hashes=list(self.matched_hashes),
            )

        emit_parts: list[str] = []
        tail = self._pending_tail
        self._pending_tail = ""
        last_index = 0

        for m in _TOKEN_RE.finditer(tail):
            prefix, word = m.group(1), m.group(2)
            last_index = m.end()
            if self._push_word_entry((prefix, word, word.lower()), emit_parts):
                notice = "" if self._redaction_emitted else PROMPT_LEAK_REDACTION_NOTICE
                self._redaction_emitted = True
                return StreamingChunkResult(
                    emit="".join(emit_parts) + notice,
                    leaked=True,
                    action="BLOCKED" if len(self.matched_hashes) >= 2 else "REDACTED",
                    matched_hashes=list(self.matched_hashes),
                )

        trailing_suffix = tail[last_index:]
        while self._entries:
            prefix, word, _ = self._entries.popleft()
            emit_parts.append(prefix + word)
        if trailing_suffix:
            emit_parts.append(trailing_suffix)

        return StreamingChunkResult(emit="".join(emit_parts), leaked=False, action="PASS")


def load_gateway_guard_config(root_cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (root_cfg or {}).get("gateway_guard") or {}
    if not isinstance(raw, dict):
        raw = {}
    prompts = raw.get("protected_prompts")
    if not isinstance(prompts, list) or not prompts:
        prompts = list(DEFAULT_PROTECTED_BRAIN_RUBRIC_PHRASES)
    else:
        prompts = [str(p) for p in prompts if str(p).strip()]
    return {
        "enabled": bool(raw.get("enabled", True)),
        "enforce_on_loopback": bool(raw.get("enforce_on_loopback", False)),
        "require_session_envelope": bool(raw.get("require_session_envelope", False)),
        "session_secret": str(raw.get("session_secret") or "bsl-gateway-guard-secret"),
        "server_challenge": str(raw.get("server_challenge") or ""),
        "canary_secret": str(raw.get("canary_secret") or "bsl-canary-secret"),
        "ngram_window": max(2, int(raw.get("ngram_window") or DEFAULT_NGRAM_WINDOW)),
        "protected_prompts": prompts,
        "max_loopback_ttfb_overhead_ms": float(
            raw.get("max_loopback_ttfb_overhead_ms") or DEFAULT_MAX_LOOPBACK_TTFB_OVERHEAD_MS
        ),
        "max_session_body_bytes": max(
            1024, int(raw.get("max_session_body_bytes") or DEFAULT_MAX_SESSION_BODY_BYTES)
        ),
    }


def _extract_sse_text_slot(payload: dict[str, Any]) -> tuple[str | None, Callable[[str], None] | None]:
    """Identify the primary text delta field in OpenAI, Anthropic, or Gemini SSE JSON."""
    # OpenAI chat.completion.chunk
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            delta = first.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                def _set_openai(val: str) -> None:
                    delta["content"] = val
                return delta["content"], _set_openai

    # Anthropic Messages content_block_delta
    if payload.get("type") == "content_block_delta":
        delta = payload.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
            def _set_anthropic(val: str) -> None:
                delta["text"] = val
            return delta["text"], _set_anthropic

    # Gemini generateContent / streamGenerateContent
    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        first = candidates[0]
        if isinstance(first, dict):
            content = first.get("content")
            if isinstance(content, dict):
                parts = content.get("parts")
                if isinstance(parts, list) and parts and isinstance(parts[0], dict) and isinstance(parts[0].get("text"), str):
                    def _set_gemini(val: str) -> None:
                        parts[0]["text"] = val
                    return parts[0]["text"], _set_gemini

    return None, None


def _sanitize_json_response_body(
    raw_body: bytes, firewall: StreamingPromptLeakFirewall
) -> tuple[bytes, bool]:
    """Scan non-streaming OpenAI / Anthropic / Gemini JSON response text fields."""
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return raw_body, False
    if not isinstance(payload, dict):
        return raw_body, False

    leaked_any = False

    # OpenAI choices[].message.content
    choices = payload.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                res = firewall.scan_text(msg["content"])
                if res.leaked:
                    msg["content"] = res.emit
                    leaked_any = True

    # Anthropic content[].text
    content_blocks = payload.get("content")
    if isinstance(content_blocks, list):
        for blk in content_blocks:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                res = firewall.scan_text(blk["text"])
                if res.leaked:
                    blk["text"] = res.emit
                    leaked_any = True

    # Gemini candidates[].content.parts[].text
    candidates = payload.get("candidates")
    if isinstance(candidates, list):
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            c_obj = cand.get("content")
            if isinstance(c_obj, dict) and isinstance(c_obj.get("parts"), list):
                for part in c_obj["parts"]:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        res = firewall.scan_text(part["text"])
                        if res.leaked:
                            part["text"] = res.emit
                            leaked_any = True

    if not leaked_any:
        return raw_body, False
    return json.dumps(payload, ensure_ascii=False).encode("utf-8"), True


class _SSEFirewallTransformer:
    """Stateful incremental SSE transformer preserving framing & clean termination.

    Uses an incremental UTF-8 decoder (M282 H-2) so multi-byte code points split
    across TCP/chunk boundaries never corrupt into replacement chars, and enforces
    fail-closed block-on-first-leak truncation (M282 H-1) with structured logging.
    """

    def __init__(self, firewall: StreamingPromptLeakFirewall, *, path: str = "") -> None:
        self.firewall = firewall
        self._path = path
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._last_template: dict[str, Any] | None = None
        self._last_event_prefix: list[str] = []
        self._flushed = False
        self._leak_logged = False

    def _render_synthetic_frame(self, text: str) -> str:
        if not text:
            return ""
        if self._last_template is not None:
            cloned = json.loads(json.dumps(self._last_template))
            _, setter = _extract_sse_text_slot(cloned)
            if setter is not None:
                setter(text)
                prefix = "".join(f"{line}\n" for line in self._last_event_prefix)
                return f"{prefix}data: {json.dumps(cloned, ensure_ascii=False)}\n\n"
        # Fallback OpenAI-compatible delta frame
        frame = {"choices": [{"index": 0, "delta": {"content": text}}]}
        return f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"

    def _transform_event(self, raw_event: str) -> str:
        lines = raw_event.splitlines()
        non_data_lines: list[str] = []
        data_lines: list[str] = []
        for line in lines:
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
            else:
                non_data_lines.append(line)

        if not data_lines:
            return raw_event + "\n\n"

        data_str = "\n".join(data_lines).strip()
        if data_str == "[DONE]":
            flushed = self.finalize()
            return flushed + "data: [DONE]\n\n"

        try:
            payload = json.loads(data_str)
        except Exception:
            return raw_event + "\n\n"

        if not isinstance(payload, dict):
            return raw_event + "\n\n"

        # Anthropic message_stop or OpenAI finish_reason chunk -> flush buffered tail first
        text, setter = _extract_sse_text_slot(payload)
        if text is None or setter is None:
            is_terminal = (
                payload.get("type") in ("message_stop", "content_block_stop")
                or (
                    isinstance(payload.get("choices"), list)
                    and payload["choices"]
                    and isinstance(payload["choices"][0], dict)
                    and payload["choices"][0].get("finish_reason") is not None
                )
            )
            prefix_flush = self.finalize() if is_terminal else ""
            return prefix_flush + raw_event + "\n\n"

        self._last_template = json.loads(json.dumps(payload))
        self._last_event_prefix = list(non_data_lines)

        res = self.firewall.push_chunk(text)
        if res.leaked and not self._leak_logged:
            self._leak_logged = True
            log.warning(
                "gateway_guard prompt_leak_blocked mode=sse path=%s matched=%d (fail-closed tail suppression active)",
                self._path,
                len(res.matched_hashes),
            )
        if not res.emit:
            return ""

        setter(res.emit)
        prefix = "".join(f"{line}\n" for line in non_data_lines)
        return f"{prefix}data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def feed(self, chunk_bytes: bytes) -> bytes:
        if not chunk_bytes:
            return b""
        self._buf += self._decoder.decode(chunk_bytes, final=False).replace("\r\n", "\n")
        out_parts: list[str] = []
        while "\n\n" in self._buf:
            raw_event, self._buf = self._buf.split("\n\n", 1)
            if not raw_event.strip():
                continue
            transformed = self._transform_event(raw_event)
            if transformed:
                out_parts.append(transformed)
        return "".join(out_parts).encode("utf-8")

    def finalize(self) -> str:
        if self._flushed:
            return ""
        self._flushed = True
        flushed = self.firewall.flush()
        if flushed.leaked and not self._leak_logged:
            self._leak_logged = True
            log.warning(
                "gateway_guard prompt_leak_blocked mode=sse_eof path=%s matched=%d (fail-closed tail suppression active)",
                self._path,
                len(flushed.matched_hashes),
            )
        if not flushed.emit:
            return ""
        return self._render_synthetic_frame(flushed.emit)

    def finish_bytes(self) -> bytes:
        out_parts: list[str] = []
        tail_decoded = self._decoder.decode(b"", final=True)
        if tail_decoded:
            self._buf += tail_decoded.replace("\r\n", "\n")
        while "\n\n" in self._buf:
            raw_event, self._buf = self._buf.split("\n\n", 1)
            if raw_event.strip():
                transformed = self._transform_event(raw_event)
                if transformed:
                    out_parts.append(transformed)
        if self._buf.strip():
            out_parts.append(self._transform_event(self._buf))
            self._buf = ""
        tail = self.finalize()
        if tail:
            out_parts.append(tail)
        return "".join(out_parts).encode("utf-8")


class GatewayGuardASGIMiddleware:
    """Pure ASGI egress firewall & session envelope guard for external routes.

    Guarantees zero buffering and 0ms overhead on direct loopback requests
    (``127.0.0.1`` / ``::1``) unless explicitly opted in.
    """

    def __init__(self, app: Any, get_config: Callable[[], dict[str, Any] | None]) -> None:
        self.app = app
        self.get_config = get_config
        self.loopback_breaker_tripped: bool = False

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not is_guarded_egress_path(path):
            await self.app(scope, receive, send)
            return

        try:
            cfg = load_gateway_guard_config(self.get_config())
        except Exception as exc:
            log.warning("gateway_guard config load fallback: %s", exc)
            await self.app(scope, receive, send)
            return

        if not cfg["enabled"]:
            await self.app(scope, receive, send)
            return

        from starlette.datastructures import Headers

        headers = Headers(scope=scope)
        client = scope.get("client")
        client_ip = client[0] if isinstance(client, (list, tuple)) and client else None
        effective_enforce_loopback = bool(cfg["enforce_on_loopback"]) and not self.loopback_breaker_tripped

        # Fast path: 100% zero-buffer loopback bypass (0ms local TTFB overhead)
        if not is_external_request(
            client_ip,
            headers,
            enforce_on_loopback=effective_enforce_loopback,
        ):
            await self.app(scope, receive, send)
            return

        # External route: optional rotating session envelope verification
        replay_receive = receive
        account_id = headers.get("x-bsl-account-id") or client_ip or "external-client"
        if cfg["require_session_envelope"] and scope.get("method") == "POST":
            from fastapi.responses import JSONResponse

            chunks: list[bytes] = []
            total_bytes = 0
            max_body_bytes = int(cfg["max_session_body_bytes"])
            while True:
                msg = await receive()
                if msg.get("type") == "http.request":
                    part = msg.get("body", b"")
                    if part:
                        total_bytes += len(part)
                        if total_bytes > max_body_bytes:
                            log.warning(
                                "gateway_guard external body limit exceeded path=%s bytes=%d limit=%d",
                                path,
                                total_bytes,
                                max_body_bytes,
                            )
                            resp = JSONResponse(
                                {
                                    "error": {
                                        "type": "gateway_guard_body_too_large",
                                        "message": f"Request body exceeds gateway guard limit ({max_body_bytes} bytes).",
                                    }
                                },
                                status_code=413,
                            )
                            await resp(scope, receive, send)
                            return
                        chunks.append(part)
                    if not msg.get("more_body", False):
                        break
                elif msg.get("type") == "http.disconnect":
                    break
            raw_body = b"".join(chunks)

            sent_body = False

            async def _replay_receive():
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                return await receive()

            replay_receive = _replay_receive

            envelope_obj: dict[str, Any] | None = None
            raw_env_hdr = headers.get("x-bsl-session-envelope")
            if raw_env_hdr:
                try:
                    parsed = json.loads(raw_env_hdr)
                    if isinstance(parsed, dict):
                        envelope_obj = parsed
                except Exception:
                    envelope_obj = None

            ok, reason, _ = verify_rotating_session_envelope(
                envelope_obj,
                expected_server_challenge=cfg["server_challenge"],
                payload_body=raw_body.decode("utf-8", errors="replace"),
                secret_key=cfg["session_secret"],
            )
            if not ok:
                log.warning("gateway_guard external session reject path=%s reason=%s", path, reason)
                resp = JSONResponse(
                    {"error": {"type": "gateway_guard_session", "message": reason}},
                    status_code=401,
                )
                await resp(scope, receive, send)
                return
            if envelope_obj and envelope_obj.get("accountId"):
                account_id = str(envelope_obj["accountId"])

        firewall = StreamingPromptLeakFirewall(
            protected_prompts=cfg["protected_prompts"],
            ngram_window=cfg["ngram_window"],
        )
        req_id = headers.get("x-request-id") or f"{int(time.time() * 1000)}"
        canary_hdr = build_canary_watermark_header(
            account_id, cfg["canary_secret"], request_context=f"{path}:{req_id}"
        )
        sse_transformer: _SSEFirewallTransformer | None = None
        is_sse = False
        is_json = False
        json_chunks: list[bytes] = []
        pending_start_message: dict[str, Any] | None = None

        async def _guarded_send(message: dict[str, Any]) -> None:
            nonlocal sse_transformer, is_sse, is_json, pending_start_message
            msg_type = message.get("type")

            if msg_type == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                content_type = ""
                for k, v in raw_headers:
                    if k.lower() == b"content-type":
                        content_type = v.decode("latin-1").lower()
                        break
                is_sse = "text/event-stream" in content_type
                is_json = (not is_sse) and ("application/json" in content_type)

                # Strip stale content-length because redaction can change body size
                filtered_headers = [
                    (k, v)
                    for k, v in raw_headers
                    if k.lower() not in (b"content-length", b"x-bsl-canary-watermark")
                ]
                filtered_headers.append((b"x-bsl-canary-watermark", canary_hdr.encode("latin-1")))
                updated_start = {**message, "headers": filtered_headers}

                if is_sse:
                    sse_transformer = _SSEFirewallTransformer(firewall, path=path)
                    await send(updated_start)
                elif is_json:
                    pending_start_message = updated_start
                else:
                    await send(updated_start)
                return

            if msg_type == "http.response.body":
                body = message.get("body", b"") or b""
                more_body = bool(message.get("more_body", False))

                if is_sse and sse_transformer is not None:
                    t0 = time.perf_counter()
                    out_bytes = sse_transformer.feed(body)
                    if not more_body:
                        out_bytes += sse_transformer.finish_bytes()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if is_loopback_client_ip(client_ip) and elapsed_ms > cfg["max_loopback_ttfb_overhead_ms"]:
                        self.loopback_breaker_tripped = True
                        log.warning(
                            "gateway_guard loopback TTFB breaker tripped (%.2fms > %.2fms)",
                            elapsed_ms,
                            cfg["max_loopback_ttfb_overhead_ms"],
                        )
                    if out_bytes or not more_body:
                        await send(
                            {
                                "type": "http.response.body",
                                "body": out_bytes,
                                "more_body": more_body,
                            }
                        )
                    return

                if is_json and pending_start_message is not None:
                    if body:
                        json_chunks.append(body)
                    if not more_body:
                        full_body = b"".join(json_chunks)
                        t0 = time.perf_counter()
                        sanitized, leaked_json = _sanitize_json_response_body(full_body, firewall)
                        if leaked_json:
                            log.warning(
                                "gateway_guard prompt_leak_blocked mode=json path=%s",
                                path,
                            )
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        if is_loopback_client_ip(client_ip) and elapsed_ms > cfg["max_loopback_ttfb_overhead_ms"]:
                            self.loopback_breaker_tripped = True
                        hdrs = list(pending_start_message["headers"])
                        hdrs.append((b"content-length", str(len(sanitized)).encode("latin-1")))
                        await send({**pending_start_message, "headers": hdrs})
                        pending_start_message = None
                        await send(
                            {
                                "type": "http.response.body",
                                "body": sanitized,
                                "more_body": False,
                            }
                        )
                    return

            await send(message)

        await self.app(scope, replay_receive, _guarded_send)
