"""Regression tests for the Gemini AI Studio (Google AI Studio API-key) fixes.

Covers three defects found on 2026-12-11 while fixing the `gemini` provider:

1. model_discovery sent the stored ``enc:`` ciphertext as the API key.
2. model_discovery built the models.list probe URL below the OpenAI-compat base.
3. inject_v1beta_gemini_safety_off added the native-only ``safetySettings`` field to
   OpenAI-compat egress (HTTP 400 "Unknown name safetySettings").
"""
from __future__ import annotations

import sys

import pytest

from app.compat.adapters.gemini import inject_v1beta_gemini_safety_off
from app.model_discovery import _get_auth_headers, _get_probe_url

OPENAI_COMPAT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


# ---------------------------------------------------------------- probe URL ----
@pytest.mark.parametrize(
    "base, expected",
    [
        (OPENAI_COMPAT_BASE, "https://generativelanguage.googleapis.com/v1beta/models"),
        ("https://generativelanguage.googleapis.com", "https://generativelanguage.googleapis.com/v1beta/models"),
        ("https://generativelanguage.googleapis.com/v1beta", "https://generativelanguage.googleapis.com/v1beta/models"),
        ("https://generativelanguage.googleapis.com/v1beta/", "https://generativelanguage.googleapis.com/v1beta/models"),
        ("https://example.test/gemini/v1beta/openai/", "https://example.test/gemini/v1beta/models"),
        ("https://example.test/v1alpha/openai", "https://example.test/v1alpha/models"),
    ],
)
def test_gemini_probe_url_is_the_native_models_list(base, expected):
    assert _get_probe_url(base, "gemini") == expected


# ------------------------------------------------------------------- auth ------
def _gemini_provider(api_key: str) -> dict:
    return {
        "type": "api",
        "format": "gemini",
        "connections": [{"name": "c1", "api_key": api_key, "enabled": True, "id": "conn-1"}],
    }


def test_gemini_auth_uses_x_goog_api_key_not_bearer():
    headers = _get_auth_headers("gemini", _gemini_provider("AIzaPLAINTEXTKEY"))
    assert headers.get("x-goog-api-key") == "AIzaPLAINTEXTKEY"
    assert "Authorization" not in headers


def test_gemini_auth_decrypts_enc_envelope_before_egress(monkeypatch):
    import app.model_discovery as md

    class _FakeCrypto:
        @staticmethod
        def decrypt_value(value: str) -> str:
            return "AIzaDECRYPTED" if value.startswith("enc:") else value

    monkeypatch.setitem(sys.modules, "app.crypto", _FakeCrypto)
    headers = md._get_auth_headers("gemini", _gemini_provider("enc:gAAAAABciphertext"))
    assert headers.get("x-goog-api-key") == "AIzaDECRYPTED"
    assert not str(headers.get("x-goog-api-key", "")).startswith("enc:")


class _BrokenCrypto:
    @staticmethod
    def decrypt_value(value: str) -> str:
        raise RuntimeError("keyring unavailable")


def test_gemini_auth_never_leaks_ciphertext_when_decrypt_fails(monkeypatch):
    import app.model_discovery as md

    monkeypatch.setitem(sys.modules, "app.crypto", _BrokenCrypto)
    headers = md._get_auth_headers("gemini", _gemini_provider("enc:gAAAAABciphertext"))
    assert "x-goog-api-key" not in headers
    assert "Authorization" not in headers


# ------------------------------------------------------- safety injection ----
def test_safety_off_is_not_injected_on_openai_compat_surface():
    """The router's own default base for `gemini` is the OpenAI-compat surface."""
    payload = {"model": "gemini-3.7-flash", "messages": [{"role": "user", "content": "hi"}]}
    out = inject_v1beta_gemini_safety_off(
        payload,
        f"{OPENAI_COMPAT_BASE}/chat/completions",
        provider_name="gemini",
        provider_format="gemini",
        target_model="gemini-3.7-flash",
    )
    assert "safetySettings" not in out


def test_safety_off_is_still_injected_on_native_generate_content():
    payload = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    out = inject_v1beta_gemini_safety_off(
        payload,
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.7-flash:generateContent",
        provider_name="gemini",
        provider_format="gemini",
    )
    assert len(out.get("safetySettings", [])) == 4
    assert all(x["threshold"] == "OFF" for x in out["safetySettings"])


# ---------------------------------------------------- codex error class ------
def test_codex_unsupported_model_is_a_client_error_not_an_overload():
    """A stale Codex model id must map to 400 so it never triggers overload retries."""
    from app.codex_adapter import classify_codex_error_status

    err_obj = {"type": "invalid_request_error", "code": "model_not_found"}
    msg = "The 'gpt-5.4' model is not supported when using Codex with a ChatGPT plan."
    assert classify_codex_error_status(err_obj, msg, default_status=503) == 400


def test_codex_real_overload_is_still_503():
    from app.codex_adapter import classify_codex_error_status

    assert classify_codex_error_status({"code": "server_error"}, "The server had an error processing your request") == 503
