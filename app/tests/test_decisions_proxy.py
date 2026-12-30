"""Tests for the Decisions API pass-through (POST /v1/decisions).

The app runs in-process and the upstream HTTP call is stubbed, so no network is
touched. Covers the client contract and the exact upstream request shape.
"""
import pytest
from fastapi.testclient import TestClient

import app.main as main
import app.routers.decisions as decisions

pytestmark = pytest.mark.timeout(60)

ROUTE = "/v1/decisions"
VALID = {
    "model": "gemini/gemini-decision-1",
    "input": "The mug arrived cracked.",
    "questions": {"damaged": {"type": "noul", "instructions": "Did it arrive damaged?"}},
}


class FakeUpstream:
    def __init__(self, status=200, body=b'{"answers":{}}', content_type="application/json"):
        self.status_code = status
        self.content = body
        self.headers = {"content-type": content_type}
        self.text = body.decode("utf-8", "replace")


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def post(self, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": dict(headers or {}), "json": dict(json or {})})
        return self.reply


class Harness:
    """Records what the route would send upstream and lets a test choose the reply."""

    def __init__(self, monkeypatch, config, reply=None, raise_exc=None, breaker=None):
        self.config = config
        self.client = FakeClient(reply or FakeUpstream())
        self.raise_exc = raise_exc
        self.breaker = breaker
        self.conn = {"api_key": "TEST-KEY-123", "base_url": "https://example.invalid/v1beta/openai/"}
        self.resolved = []
        self.table = {
            "cs_get_config": lambda: self.config,
            "_safe_request_json": main._safe_request_json,
            "_resolve_namespaced_model": self._ns_resolve,
            "find_provider_for_model": lambda model, cfg: None,
            "get_breaker": lambda: self.breaker,
            "resolve_active_connection": self._resolve,
            "_get_client_for_proxy": lambda proxy: self.client,
            "_effective_egress_proxy": lambda conn, provider: None,
            "_strip_bsl_identity_headers": lambda headers: headers,
            "_STEALTH_USER_AGENTS": {"gemini": "UA-GEMINI-TEST"},
        }
        monkeypatch.setattr(decisions, "_hook", lambda name, fallback=None: self.table.get(name, fallback))

    @staticmethod
    def _ns_resolve(model):
        if not isinstance(model, str) or "/" not in model:
            return None, None
        provider, _, raw = model.partition("/")
        return provider, raw

    def _resolve(self, config, provider_name, model_id, breaker=None, exclude_indexes=None):
        self.resolved.append((provider_name, model_id))
        return self.conn, 0


def _config(with_decision=True):
    models = [{"id": "gemini-3.7-flash", "name": "Flash", "enabled": True}]
    if with_decision:
        models.append({"id": "gemini-decision-1", "name": "Decision 1", "enabled": False})
    return {"providers": {"gemini": {"models": models}}}


@pytest.fixture
def http():
    """Standalone app holding only the decisions router (no lifespan, no network).

    The module is tested before it is wired into app.main, so an untested route
    can never reach a serving process.
    """
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(decisions.router)
    bad_body = main._BSLInvalidRequestBody
    app.add_exception_handler(bad_body, main.app.exception_handlers[bad_body])
    return TestClient(app)


# ── request validation ──────────────────────────────────────────────────────


def test_route_is_registered_on_the_real_app():
    """Wiring proof: fails until app.main includes the decisions router."""
    paths = {getattr(r, "path", None) for r in main.app.routes}
    assert ROUTE in paths


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"input": "x", "questions": {"q": {"type": "noul"}}},
        {**VALID, "model": "   "},
        {**VALID, "input": ""},
        {**VALID, "input": 7},
        {**VALID, "questions": {}},
        {**VALID, "questions": "yes"},
    ],
)
def test_invalid_body_returns_json_400(http, body):
    response = http.post(ROUTE, json=body)
    assert response.status_code == 400
    assert isinstance(response.json().get("detail"), str)


def test_malformed_json_returns_json_400(http):
    response = http.post(ROUTE, content=b"{invalid", headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_json_body"


# ── model allow-list ─────────────────────────────────────────────────────────


def test_unlisted_model_is_refused_before_any_upstream_call(monkeypatch, http):
    harness = Harness(monkeypatch, _config(with_decision=False))
    response = http.post(ROUTE, json=VALID)
    assert response.status_code == 404
    assert harness.client.calls == []


def test_unlisted_id_cannot_ride_the_namespace_fallback(monkeypatch, http):
    harness = Harness(monkeypatch, _config())
    response = http.post(ROUTE, json={**VALID, "model": "gemini/not-a-real-model"})
    assert response.status_code == 404
    assert harness.client.calls == []


# ── upstream request shape ───────────────────────────────────────────────────


def test_happy_path_forwards_model_input_and_questions(monkeypatch, http):
    harness = Harness(monkeypatch, _config())
    response = http.post(ROUTE, json=VALID)
    assert response.status_code == 200
    assert harness.client.calls[0]["json"] == {
        "model": "gemini-decision-1",
        "input": VALID["input"],
        "questions": VALID["questions"],
    }
    assert harness.resolved == [("gemini", "gemini-decision-1")]


def test_upstream_url_key_header_and_user_agent(monkeypatch, http):
    harness = Harness(monkeypatch, _config())
    http.post(ROUTE, json=VALID)
    sent = harness.client.calls[0]
    assert sent["url"] == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert sent["headers"]["x-goog-api-key"] == "TEST-KEY-123"
    assert sent["headers"]["User-Agent"] == "UA-GEMINI-TEST"
    assert "Authorization" not in sent["headers"]


def test_upstream_error_is_passed_through_unchanged(monkeypatch, http):
    body = b'{"error":{"code":400,"message":"bad question"}}'
    Harness(monkeypatch, _config(), reply=FakeUpstream(status=400, body=body))
    response = http.post(ROUTE, json=VALID)
    assert response.status_code == 400
    assert response.content == body


def test_non_json_upstream_body_is_passed_through(monkeypatch, http):
    body = b"<html>bad gateway</html>"
    Harness(monkeypatch, _config(), reply=FakeUpstream(status=502, body=body, content_type="text/html"))
    response = http.post(ROUTE, json=VALID)
    assert response.status_code == 502
    assert response.content == body


# ── failure paths ────────────────────────────────────────────────────────────


class FakeBreaker:
    def __init__(self):
        self.selections = []
        self.outcomes = []

    def record_selection(self, provider, model, index):
        self.selections.append((provider, model, index))

    def record_outcome(self, provider, model, index, status_code, error_msg="", out_tokens=0):
        self.outcomes.append((provider, model, index, status_code, error_msg))


class RaisingClient:
    def __init__(self, exc):
        self.exc = exc

    async def post(self, url, headers=None, json=None):
        raise self.exc


def test_transport_failure_returns_502_and_reports_to_breaker(monkeypatch, http):
    import httpx

    breaker = FakeBreaker()
    harness = Harness(monkeypatch, _config(), breaker=breaker)
    harness.client = RaisingClient(httpx.ConnectError("dial tcp: i/o timeout"))
    response = http.post(ROUTE, json=VALID)
    assert response.status_code == 502
    assert "unreachable" in response.json()["detail"]
    assert breaker.outcomes and breaker.outcomes[0][3] == 502
    assert breaker.selections == [("gemini", "gemini-decision-1", 0)]


def test_breaker_receives_status_and_error_text_for_non_200(monkeypatch, http):
    breaker = FakeBreaker()
    harness = Harness(monkeypatch, _config(), breaker=breaker)
    harness.client = FakeClient(
        FakeUpstream(status=429, body=b'{"error":"rate limited"}')
    )
    response = http.post(ROUTE, json=VALID)
    assert response.status_code == 429
    assert breaker.outcomes == [("gemini", "gemini-decision-1", 0, 429, '{"error":"rate limited"}')]


def test_no_available_connection_returns_503(monkeypatch, http):
    harness = Harness(monkeypatch, _config())
    # Swap the hook-table entry itself: the table holds the bound method, so
    # patching harness._resolve afterwards would never reach the route.
    harness.table["resolve_active_connection"] = lambda *a, **k: (None, None)
    response = http.post(ROUTE, json=VALID)
    assert response.status_code == 503
    assert harness.client.calls == []
