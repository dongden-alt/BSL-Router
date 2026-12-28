"""Strict scope & behavior tests for DeepAI (`bslforge/deepai-*`) `max` reasoning effort support."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import httpx
import pytest

from app import main


def test_nonstream_budget_for_strictly_scoped_to_bslforge_deepai_high_or_max(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_nonstream_budget_for` returns `720.0` ONLY for BSL Forge DeepAI sub-providers at extended effort,
    `_header_wait_timeout_for` returns `560.0` ONLY for BSL Forge DeepAI sub-providers,
    and leaves `NONSTREAM_TOTAL_BUDGET` (`120.0`) + `HEADER_WAIT_TIMEOUT` (`300.0`) untouched for every other provider, sub-provider, and effort.
    """
    # Positive matches across all BSL Forge provider aliases, DeepAI sub-prefixes, and extended effort strings
    for prov_alias in ("bslforge", "bsl-forge", "chat2api", " BSLFORGE "):
        for model_id in (
            "deepai-theos/claude-opus-5-5",
            "deepai-free/glm-5.4",
            "deepai-theos/claude-sonnet-5-5",
            "deepai-theos/qwen-3.8-max-prime",
            "deepai-theos/gemini-4-carbon",
            "deepai/claude-opus-5-5",
            "deepai-web/claude-sonnet-5-5",
            "deepai-paid/claude-opus-5-5",
            "bslforge/deepai/claude-opus-5-5",
            "bsl-forge/deepai/claude-opus-5-5",
            "chat2api/deepai/claude-opus-5-5",
            "deepai-free/gemini-web-test",
            " DEEPAI-THEOS/CLAUDE-OPUS-5-5 ",
        ):
            assert main._header_wait_timeout_for(prov_alias, model_id) == 560.0
            for eff in (
                "high",
                "thinking",
                "enabled",
                "adaptive",
                "xhigh",
                "extra-high",
                "extra_high",
                "extra high",
                "max",
                "maximum",
                "ultra",
                " MAX ",
            ):
                assert main._nonstream_budget_for(prov_alias, model_id, eff) == 720.0

    # Suffix-encoded DeepAI models with unset/auto effort also receive extended non-stream budget
    for sfx_model in (
        "deepai-theos/claude-opus-5-5-max",
        "deepai-theos/qwen-3.8-max-prime-xhigh",
        "deepai-free/glm-5.4-extra-high",
        "deepai-free/claude-sonnet-5-5-thinking",
        "deepai-free/claude-opus-5-5-high",
        "deepai-free/claude-opus-5-5-max-free",
        "deepai-free/claude-opus-5-5-free-max",
        "deepai-theos/qwen-3.8-max-max",
    ):
        assert main._nonstream_budget_for("bslforge", sfx_model, None) == 720.0
        assert main._nonstream_budget_for("bslforge", sfx_model, "auto") == 720.0
        assert main._nonstream_budget_for("bslforge", sfx_model, "low") == main.NONSTREAM_TOTAL_BUDGET
        assert main._nonstream_budget_for("bslforge", sfx_model, "off") == main.NONSTREAM_TOTAL_BUDGET
        assert main._nonstream_budget_for("bslforge", sfx_model, "none") == main.NONSTREAM_TOTAL_BUDGET

    # Canonical Qwen Max base names (not effort suffixes) do NOT over-allocate 720.0s when effort is unset/auto
    for base_max_model in (
        "deepai-theos/qwen-3.8-max",
        "deepai-free/qwen3.8-max",
        "deepai-free/qwen4-max",
        "deepai-free/qwen4-max-free",
    ):
        assert main._nonstream_budget_for("bslforge", base_max_model, None) == main.NONSTREAM_TOTAL_BUDGET
        assert main._nonstream_budget_for("bslforge", base_max_model, "auto") == main.NONSTREAM_TOTAL_BUDGET
        assert main._nonstream_budget_for("bslforge", base_max_model, "max") == 720.0

    # Lower/off/auto effort on unsuffixed bslforge/deepai-* -> standard 120.0s budget
    for eff in ("low", "medium", "minimal", "none", "off", "auto", "", None):
        assert main._nonstream_budget_for("bslforge", "deepai-theos/claude-opus-5-5", eff) == main.NONSTREAM_TOTAL_BUDGET

    # Non-DeepAI sub-providers on bslforge (INCLUDING unanchored "deepai-" substrings and underscore `deepai_free/*`)
    # -> standard 120.0s non-stream & non-560s header wait even at effort="max"
    for non_deepai_forge_model in (
        "qwen-free/qwen4-max",
        "qwen-free/my-deepai-clone",
        "zai-free/glm-deepai-eval",
        "zai-free/glm-5.4-max",
        "deepai_free/claude-opus-5-5",
        "gemini-paid/gemini-4-hydrogen",
        "opencode-free/seaglass-alpha-free",
        "inferway-free/anthropic/claude-sonnet-5.5",
        "",
        None,
    ):
        assert main._nonstream_budget_for("bslforge", non_deepai_forge_model, "max") == main.NONSTREAM_TOTAL_BUDGET
        if non_deepai_forge_model != "gemini-paid/gemini-4-hydrogen":
            assert main._header_wait_timeout_for("bslforge", non_deepai_forge_model) == main.HEADER_WAIT_TIMEOUT
        else:
            assert main._header_wait_timeout_for("bslforge", non_deepai_forge_model) == main.BSLFORGE_QUEUED_HEADER_WAIT_TIMEOUT

    # Non-bslforge providers -> standard 120.0s non-stream & 300.0s header wait even if model string starts with "deepai-"
    for prov, mdl in (
        ("openrouter", "anthropic/claude-opus-4-6"),
        ("openrouter", "deepai-theos/claude-opus-5-5"),
        ("openai", "gpt-5.4"),
        ("anthropic", "claude-opus-4-6"),
        ("numesai", "dealignai/glm-5.3-uncensored-fp8:free"),
        ("kiro", "claude-sonnet-4-5"),
        (None, None),
    ):
        assert main._nonstream_budget_for(prov, mdl, "max") == main.NONSTREAM_TOTAL_BUDGET
        assert main._header_wait_timeout_for(prov, mdl) == main.HEADER_WAIT_TIMEOUT

    # Respects test/operator monkeypatching in BOTH directions (including downward DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET < NONSTREAM_TOTAL_BUDGET)
    monkeypatch.setattr(main, "NONSTREAM_TOTAL_BUDGET", 42.5)
    assert main._nonstream_budget_for("openai", "gpt-5.4", "max") == 42.5
    assert main._nonstream_budget_for("bslforge", "qwen-free/qwen4-max", "max") == 42.5
    assert main._nonstream_budget_for("bslforge", "deepai-theos/claude-opus-5-5", "low") == 42.5
    assert main._nonstream_budget_for("bslforge", "deepai-theos/claude-opus-5-5", "max") == 720.0
    monkeypatch.setattr(main, "DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET", 25.0)
    assert main._nonstream_budget_for("bslforge", "deepai-theos/claude-opus-5-5", "max") == 25.0


def test_deepai_inbound_effort_precedence_and_nonstream_wait_for_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    1. `bslforge/deepai-*` effort precedence across `thinking: auto`, `max`, `high`, and `off` rows for both
       `client_wants_gemini=True` (advisory vs explicit `max`/`off`) and `client_wants_gemini=False` (direct API override).
    2. Non-DeepAI routes (`bslforge/qwen-free/qwen4-max`) remain 100% unchanged under `client_wants_gemini=True`.
    3. Non-stream `asyncio.wait_for` dispatch passes `DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET` (`720.0`) for DeepAI `max`
       and `NONSTREAM_TOTAL_BUDGET` (`120.0`) for non-DeepAI routes.
    """
    test_cfg: Dict[str, Any] = {
        "providers": {
            "bslforge": {
                "type": "custom",
                "format": "openai",
                "name": "BSL Forge",
                "base_url": "http://127.0.0.1:6970/v1",
                "connections": [{"name": "local", "api_key": "sk-test", "enabled": True}],
                "models": [
                    {"id": "deepai-free/claude-opus-5-5", "thinking": "max", "enabled": True, "connection_indexes": [0]},
                    {"id": "deepai-free/claude-sonnet-5-5", "thinking": "max", "enabled": True, "connection_indexes": [0]},
                    {"id": "deepai-free/glm-5.4", "thinking": "max", "enabled": True, "connection_indexes": [0]},
                    {"id": "deepai-free/qwen-3.8-max-prime", "thinking": "auto", "enabled": True, "connection_indexes": [0]},
                    {"id": "deepai-free/gemini-4-carbon", "thinking": "high", "enabled": True, "connection_indexes": [0]},
                    {"id": "deepai-free/kimi-k2.6", "thinking": "off", "enabled": True, "connection_indexes": [0]},
                    {"id": "deepai-free/claude-fable-5-2", "thinking": "off", "enabled": True, "connection_indexes": [0]},
                    {"id": "qwen-free/qwen4-max", "thinking": "auto", "enabled": True, "connection_indexes": [0]},
                    {"id": "qwen-free/my-deepai-clone", "thinking": "off", "enabled": True, "connection_indexes": [0]},
                ],
            }
        },
        "combos": [
            {
                "alias": "DeepAI-Opus-Low-Combo",
                "chain": [
                    {"provider": "bslforge", "model": "deepai-free/claude-opus-5-5", "thinking": "low"},
                ],
            }
        ],
        "aliases": {},
        "tools": {},
    }
    monkeypatch.setattr(main, "cs_get_config", lambda: test_cfg)
    monkeypatch.setattr(main.obs, "log_request", lambda **_kw: None)

    sent_bodies: List[Dict[str, Any]] = []
    observed_wait_for_timeouts: List[float] = []
    real_wait_for = asyncio.wait_for

    async def _recording_wait_for(aw: Any, timeout: Any = None):
        if timeout is not None:
            observed_wait_for_timeouts.append(float(timeout))
        return await real_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(asyncio, "wait_for", _recording_wait_for)

    class _FakeUpstreamClient:
        def build_request(
            self,
            method: str,
            url: str,
            *,
            content: Any = None,
            json: Any = None,
            headers: Any = None,
            **_kw: Any,
        ) -> httpx.Request:
            if json is not None:
                body_obj = dict(json)
            elif content is not None:
                raw = content.decode("utf-8") if isinstance(content, (bytes, bytearray)) else str(content)
                body_obj = __import__("json").loads(raw)
            else:
                body_obj = {}
            sent_bodies.append(body_obj)
            return httpx.Request(method, url, json=body_obj, headers=headers)

        async def send(self, request: httpx.Request, *, stream: bool = False, **_kw: Any) -> httpx.Response:
            if stream:
                sse_body = (
                    b'data: {"id":"chatcmpl-test","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Answer is 649."},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":6,"total_tokens":18}}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    content=sse_body,
                    headers={"content-type": "text/event-stream"},
                    request=request,
                )
            resp_json = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Answer is 649."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            }
            return httpx.Response(200, json=resp_json, request=request)

    fake_client = _FakeUpstreamClient()
    monkeypatch.setattr(main, "http_client", fake_client)
    monkeypatch.setattr(main, "_get_client_for_proxy", lambda *_a, **_kw: fake_client)
    monkeypatch.setattr(main, "_effective_egress_proxy", lambda *_a, **_kw: "")

    async def _dispatch(
        model_name: str,
        extra: Dict[str, Any],
        *,
        gemini_client: bool = True,
        stream_buffer: bool = False,
    ) -> Dict[str, Any]:
        test_cfg["upstream_stream_buffer"] = {"enabled": stream_buffer}
        sent_bodies.clear()
        observed_wait_for_timeouts.clear()
        req_body = {
            "model": model_name,
            "messages": [{"role": "user", "content": "7^2026 mod 1000"}],
            "stream": False,
            **extra,
        }
        await main._process_chat_completion_pass(req_body, client_wants_gemini=gemini_client)
        assert sent_bodies, f"expected upstream send for {model_name}"
        return sent_bodies[-1]

    # 1a. StreamBuffer=True (default Router behavior): verifies runtime `560.0s` header wait on `bslforge/deepai-*`
    #     and `300.0s` (`HEADER_WAIT_TIMEOUT`) on non-DeepAI `bslforge/qwen-free/*`.
    qwen_sb = asyncio.run(
        _dispatch(
            "bslforge/deepai-theos/qwen-3.8-max-prime",
            {"reasoning_effort": "max"},
            gemini_client=True,
            stream_buffer=True,
        )
    )
    assert qwen_sb.get("enable_thinking") is True
    assert qwen_sb.get("reasoning_effort") == "xhigh"
    assert 560.0 in observed_wait_for_timeouts

    non_deepai_sb = asyncio.run(
        _dispatch(
            "bslforge/qwen-free/qwen4-max",
            {"reasoning_effort": "max"},
            gemini_client=True,
            stream_buffer=True,
        )
    )
    assert "reasoning_effort" not in non_deepai_sb
    assert 300.0 in observed_wait_for_timeouts
    assert 560.0 not in observed_wait_for_timeouts

    # 1b. Direct non-stream (`stream_buffer=False`): verifies runtime `720.0s` (`DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET`)
    qwen_sent = asyncio.run(_dispatch("bslforge/deepai-theos/qwen-3.8-max-prime", {"reasoning_effort": "max"}, gemini_client=True))
    assert qwen_sent.get("enable_thinking") is True
    assert qwen_sent.get("reasoning_effort") == "xhigh"
    assert 720.0 in observed_wait_for_timeouts

    # 2. `deepai-theos/claude-opus-5-5` (sibling `thinking: max`):
    #    - No client effort -> `max`
    #    - Gemini client advisory `low` -> keeps operator `max`
    #    - Gemini client explicit `off` -> honors explicit opt-out
    #    - Direct OpenAI client (`gemini_client=False`) explicit `low` -> honors caller `low` (120.0s budget)
    opus_default = asyncio.run(_dispatch("bslforge/deepai-theos/claude-opus-5-5", {}, gemini_client=True))
    assert (opus_default.get("output_config") or {}).get("effort") == "max"
    assert 720.0 in observed_wait_for_timeouts

    opus_gem_advisory_low = asyncio.run(
        _dispatch("bslforge/deepai-theos/claude-opus-5-5", {"reasoning_effort": "low"}, gemini_client=True)
    )
    assert (opus_gem_advisory_low.get("output_config") or {}).get("effort") == "max"

    opus_gem_opt_off = asyncio.run(
        _dispatch("bslforge/deepai-theos/claude-opus-5-5", {"reasoning_effort": "off"}, gemini_client=True)
    )
    assert opus_gem_opt_off.get("reasoning_effort") == "none"
    assert 120.0 in observed_wait_for_timeouts

    opus_oai_low = asyncio.run(
        _dispatch("bslforge/deepai-theos/claude-opus-5-5", {"reasoning_effort": "low"}, gemini_client=False)
    )
    assert (opus_oai_low.get("output_config") or {}).get("effort") == "low"
    assert 120.0 in observed_wait_for_timeouts

    # 3. `deepai-free/kimi-k2.6` and `deepai-free/claude-fable-5-2` (`thinking: off` locked in config)
    #    + client `reasoning_effort="max"` -> strictly stamps `reasoning_effort="none"` and uses 120.0s budget
    kimi_locked_off = asyncio.run(
        _dispatch("bslforge/deepai-free/kimi-k2.6", {"reasoning_effort": "max"}, gemini_client=False)
    )
    assert kimi_locked_off.get("reasoning_effort") == "none"
    assert 120.0 in observed_wait_for_timeouts
    assert 720.0 not in observed_wait_for_timeouts

    fable_locked_off = asyncio.run(
        _dispatch("bslforge/deepai-theos/claude-fable-5-2", {"reasoning_effort": "max"}, gemini_client=False)
    )
    assert fable_locked_off.get("reasoning_effort") == "none"
    assert 120.0 in observed_wait_for_timeouts
    assert 720.0 not in observed_wait_for_timeouts

    # 3b. `combo_thinking_override` takes precedence over sibling `thinking: max` and client `reasoning_effort="max"`
    combo_override_low = asyncio.run(
        _dispatch("DeepAI-Opus-Low-Combo", {"reasoning_effort": "max"}, gemini_client=False)
    )
    assert (combo_override_low.get("output_config") or {}).get("effort") == "low"
    assert 120.0 in observed_wait_for_timeouts
    assert 720.0 not in observed_wait_for_timeouts

    # 3c. `deepai-web/*`, `deepai-paid/*`, and `deepai/*` all inherit sibling `deepai-free/<slug>` (`thinking: max`)
    for sib_prefix in ("deepai-web", "deepai-paid", "deepai"):
        sib_sent = asyncio.run(_dispatch(f"bslforge/{sib_prefix}/claude-sonnet-5-5", {}, gemini_client=True))
        assert (sib_sent.get("output_config") or {}).get("effort") == "max"
        assert 720.0 in observed_wait_for_timeouts

    # 4. `deepai-free/glm-5.4` (`thinking: max`) + `deepai-theos/gemini-4-carbon` (`high -> max` upgrade)
    glm_sent = asyncio.run(_dispatch("bslforge/deepai-free/glm-5.4", {}, gemini_client=True))
    assert glm_sent.get("reasoning_effort") == "max"

    carbon_sent = asyncio.run(
        _dispatch("bslforge/deepai-theos/gemini-4-carbon", {"reasoning_effort": "max"}, gemini_client=True)
    )
    assert carbon_sent.get("reasoning_effort") == "max"
    assert 720.0 in observed_wait_for_timeouts

    # 5. Control: non-DeepAI `bslforge/qwen-free/qwen4-max` (`thinking: auto`) and `qwen-free/my-deepai-clone` (`thinking: off`)
    #    MUST STILL strip advisory `reasoning_effort`, NEVER receive DeepAI's `reasoning_effort="none"` stamp,
    #    and use `NONSTREAM_TOTAL_BUDGET` (`120.0s`)!
    non_deepai_qwen = asyncio.run(
        _dispatch("bslforge/qwen-free/qwen4-max", {"reasoning_effort": "max"}, gemini_client=True)
    )
    assert "reasoning_effort" not in non_deepai_qwen
    assert 120.0 in observed_wait_for_timeouts
    assert 720.0 not in observed_wait_for_timeouts

    non_deepai_substr_off = asyncio.run(
        _dispatch("bslforge/qwen-free/my-deepai-clone", {"reasoning_effort": "max"}, gemini_client=True)
    )
    assert non_deepai_substr_off.get("reasoning_effort") != "none"
    assert 120.0 in observed_wait_for_timeouts
    assert 720.0 not in observed_wait_for_timeouts


def test_accumulate_sse_stream_cancels_reader_on_external_timeout_and_ignores_falsy_error() -> None:
    """Verify `_accumulate_sse_stream` cancels `_nxt_t` cleanly on outer `wait_for` timeout
    and does not abort healthy streams on falsy `"error": false` / `""` metadata fields.
    """
    inner_cancelled = {"flag": False}

    class _HangingSSEResp:
        status_code = 200
        headers: Dict[str, str] = {}

        async def aiter_bytes(self):
            try:
                await asyncio.sleep(60.0)
                yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                inner_cancelled["flag"] = True
                raise

        async def aclose(self) -> None:
            return None

    class _LiveReq:
        async def is_disconnected(self) -> bool:
            return False

    async def _run_cancel_check() -> None:
        with pytest.raises((asyncio.TimeoutError, TimeoutError)):
            await asyncio.wait_for(
                main._accumulate_sse_stream(
                    _HangingSSEResp(),
                    _is_anthropic_fmt=False,
                    _target_model="deepai-theos/claude-opus-5-5",
                    _request=_LiveReq(),
                ),
                timeout=0.08,
            )
        await asyncio.sleep(0.02)

    asyncio.run(_run_cancel_check())
    assert inner_cancelled["flag"] is True

    class _FalsyErrorSSEResp:
        status_code = 200
        headers: Dict[str, str] = {}

        async def aiter_bytes(self):
            yield b'data: {"id":"c1","error":false,"choices":[]}\n\n'
            yield b'data: {"id":"c1","error":"","choices":[{"index":0,"delta":{"content":"OK_649"},"finish_reason":"stop"}]}\n\n'
            yield b"data: [DONE]\n\n"

        async def aclose(self) -> None:
            return None

    assembled = asyncio.run(
        main._accumulate_sse_stream(
            _FalsyErrorSSEResp(),
            _is_anthropic_fmt=False,
            _target_model="deepai-theos/claude-opus-5-5",
        )
    )
    assert assembled["choices"][0]["message"]["content"] == "OK_649"


def test_compaction_skip_strictly_scoped_to_bslforge_deepai() -> None:
    """Verify `_is_bslforge_deepai_compaction_skip`, `apply_compaction`, and
    `is_32k_uncensored_or_small_window_model` preserve 100k+ contexts strictly for
    `bslforge/deepai-*` (`320k` window) without altering non-DeepAI providers or sub-providers.
    """
    from app.middleware import compaction as C
    from app.models import ChatCompletionRequest, Message

    for prov in ("bslforge", "bsl-forge", "chat2api", " BSLFORGE ", ""):
        for mdl in (
            "deepai-theos/claude-opus-5-5",
            "deepai-free/glm-5.4",
            "deepai-theos/claude-sonnet-5-5",
            "deepai-theos/qwen-3.8-max-prime",
            "deepai-theos/gemini-4-carbon",
            "deepai/claude-opus-5-5",
            "deepai-web/claude-sonnet-5-5",
            "deepai-paid/claude-opus-5-5",
        ):
            eff_mdl = f"bslforge/{mdl}" if not prov else mdl
            assert C._is_bslforge_deepai_compaction_skip(prov, eff_mdl) is True
            assert C.is_32k_uncensored_or_small_window_model(prov or "bslforge", eff_mdl) is False

    # Negative scope checks: non-DeepAI bslforge sub-providers & non-bslforge providers
    for neg_prov, neg_mdl in (
        ("bslforge", "qwen-free/my-deepai-clone"),
        ("bslforge", "zai-free/glm-5.4"),
        ("bslforge", "deepai_free/claude-opus-5-5"),
        ("bslforge", "inferway-free/inferway/qwen3.8-27b-uncensored"),
        ("openrouter", "deepai-theos/claude-opus-5-5"),
        ("numesai", "dealignai/glm-5.3-uncensored-fp8:free"),
        ("crowllm", "laguna-xs-2.1-uncensored:free"),
        ("", "qwen-free/qwen4-max"),
    ):
        assert C._is_bslforge_deepai_compaction_skip(neg_prov, neg_mdl) is False

    assert C.is_32k_uncensored_or_small_window_model("crowllm", "laguna-xs-2.1-uncensored:free") is True

    # Verify `apply_compaction` returns `bslforge/deepai-*` >100k request untouched without invoking summary HTTP client
    big_chunk = "trace_record=" + ("a1b2c3d4e5f6 " * 8000)
    heavy_msgs = [
        Message(role="system", content="System auditor."),
        Message(role="user", content="NEEDLE_HEAD=9f4c2a81e7b3\n" + big_chunk),
        Message(role="assistant", content="Checking mid shard."),
        Message(role="user", content="NEEDLE_MID=18793\n" + big_chunk),
        Message(role="assistant", content="Checking tail epoch."),
        Message(role="user", content="NEEDLE_TAIL=4091\nInvoke tools."),
    ]
    req = ChatCompletionRequest(
        model="bslforge/deepai-theos/claude-opus-5-5",
        messages=heavy_msgs,
        stream=True,
    )
    cfg = {"tools": {"compaction_enabled": True, "compaction_threshold": 1000}}

    class _ExplodingClient:
        async def post(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("HTTP summary compaction must NEVER run on bslforge/deepai-*")

    out_req = asyncio.run(C.apply_compaction(req, _ExplodingClient(), cfg, provider_name="bslforge"))
    assert len(out_req.messages) == len(heavy_msgs)
    assert "NEEDLE_HEAD=9f4c2a81e7b3" in str(out_req.messages[1].content)
    assert "NEEDLE_MID=18793" in str(out_req.messages[3].content)
    assert "NEEDLE_TAIL=4091" in str(out_req.messages[5].content)


def test_compaction_skip_separates_qwen_free_from_full_context_qwen4_max() -> None:
    """Verify `_is_full_context_qwen4_max_compaction_skip` exempts full-context `qwen4-max`
    lanes (`bslforge/qoder-*`, `vsllm-o`, `bansogratis`) from the 48k guard while keeping
    `bslforge/qwen-free/qwen4-max` and other providers untouched.
    """
    from app.middleware import compaction as C
    from app.models import ChatCompletionRequest, Message

    for prov, mdl in (
        ("bslforge", "qoder-free/qwen4-max-free"),
        ("bslforge", "qoder-paid/qwen4-max"),
        ("bslforge", "qoder-web/qwen4-max"),
        ("bsl-forge", "qoder/qwen4-max"),
        ("", "bslforge/qoder-free/qwen4-max-free"),
        ("vsllm-o", "qwen4-max"),
        ("", "vsllm-o/qwen4-max"),
        ("bansogratis", "qwen4-max"),
        ("", "bansogratis/qwen4-max"),
    ):
        assert C._is_full_context_qwen4_max_compaction_skip(prov, mdl) is True
        assert C.is_32k_uncensored_or_small_window_model(prov or "bslforge", mdl) is False

    # Negative scope checks: qwen-free/qwen-web and unrelated providers MUST NOT be skipped
    for neg_prov, neg_mdl in (
        ("bslforge", "qwen-free/qwen4-max"),
        ("bslforge", "qwen-web/qwen4-max"),
        ("", "bslforge/qwen-free/qwen4-max"),
        ("bslforge", "qwen-free/qwen3.8-max"),
        ("bslforge", "qoder-free/qwen3.8-max"),
        ("bslforge", "zai-free/glm-5.4"),
        ("vsllm-o", "qwen3.8-max"),
        ("openrouter", "qwen4-max"),
        ("", "qwen-free/qwen4-max"),
    ):
        assert C._is_full_context_qwen4_max_compaction_skip(neg_prov, neg_mdl) is False

    big_chunk = "trace_record=" + ("a1b2c3d4e5f6 " * 8000)
    heavy_msgs = [
        Message(role="system", content="System auditor."),
        Message(role="user", content="NEEDLE_HEAD=qwen4head\n" + big_chunk),
        Message(role="assistant", content="Checking mid shard."),
        Message(role="user", content="NEEDLE_MID=qwen4mid\n" + big_chunk),
        Message(role="assistant", content="Checking tail epoch."),
        Message(role="user", content="NEEDLE_TAIL=qwen4tail\nReply."),
    ]
    cfg = {"tools": {"compaction_enabled": True, "compaction_threshold": 1000}}

    class _ExplodingClient:
        async def post(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("HTTP summary compaction must NEVER run on full-context qwen4-max lanes")

    for prov, mdl in (
        ("bslforge", "qoder-free/qwen4-max-free"),
        ("vsllm-o", "qwen4-max"),
        ("bansogratis", "qwen4-max"),
    ):
        req = ChatCompletionRequest(model=mdl, messages=heavy_msgs, stream=True)
        out_req = asyncio.run(C.apply_compaction(req, _ExplodingClient(), cfg, provider_name=prov))
        assert len(out_req.messages) == len(heavy_msgs)
        assert "NEEDLE_MID=qwen4mid" in str(out_req.messages[3].content)

