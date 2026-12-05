"""Operator UI: the connect modal switches the running agent to a market server safely."""
from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import make_bars
from nvda import api
from nvda.agent import Agent


@pytest.fixture()
def client(tmp_path, monkeypatch):
    csv = tmp_path / "nvda.csv"
    make_bars(80, seed=3).to_csv(csv, index=False)
    for k, v in {"ROLL_NO": "22I-0939", "DATA_MODE": "offline", "DATASET_PATH": str(csv),
                 "EVIDENCE_PATH": str(tmp_path / "ev"), "STATE_PATH": str(tmp_path / "st"),
                 "MODELS_PATH": str(tmp_path / "m"), "AGENT_ENABLED": "false"}.items():
        monkeypatch.setenv(k, v)
    started = []
    monkeypatch.setattr(Agent, "start", lambda self: started.append(self.s) or [])
    with TestClient(api.app) as c:
        c.started = started
        yield c


def _fake_session(monkeypatch, status=200, body=None, exc=None, seen=None):
    seen = seen if seen is not None else []
    def fake_get(url, headers=None, timeout=None):
        if exc:
            raise exc
        assert url.endswith("/v1/session")
        seen.append(dict(headers or {}))
        return httpx.Response(status, json=body if body is not None else
                              {"session_id": "demo-01", "phase": "WAITING"})
    monkeypatch.setattr(api.httpx, "get", fake_get)


def _connect(c, **over):
    body = {"market_api_url": "http://10.0.0.5:9000", "session_id": "demo-01",
            "market_api_token": "secret-tok", **over}
    return c.post("/connect", json=body)


def test_ui_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Connect to market server" in r.text


def test_connect_switches_agent_to_replay_without_leaking_token(client, monkeypatch):
    _fake_session(monkeypatch)
    r = _connect(client)
    assert r.status_code == 200 and r.json()["phase"] == "WAITING"
    assert "secret-tok" not in r.text
    s = api.STATE["settings"]
    assert s.replay and s.market_api_url == "http://10.0.0.5:9000" and s.session_id == "demo-01"
    assert client.started and client.started[-1].replay
    recent = client.get("/ui/recent").json()
    assert recent["connection"] == {"market_api_url": "http://10.0.0.5:9000", "session_id": "demo-01"}
    assert "secret-tok" not in client.get("/ui/recent").text + client.get("/agent/status").text


@pytest.mark.parametrize("over,code", [
    ({"market_api_url": "http://10.0.0.5:9000/v1"}, "BAD_URL"),
    ({"market_api_url": "10.0.0.5:9000"}, "BAD_URL"),
])
def test_connect_rejects_bad_input_and_keeps_current_agent(client, monkeypatch, over, code):
    before = api.STATE["agent"]
    r = _connect(client, **over)
    assert r.json()["error_code"] == code
    assert api.STATE["agent"] is before and not api.STATE["settings"].replay


@pytest.mark.parametrize("kw,code", [
    ({"status": 401}, "TOKEN_REJECTED"),
    ({"status": 500}, "UPSTREAM_ERROR"),
    ({"body": {"session_id": "other", "phase": "OPEN"}}, "SESSION_MISMATCH"),
    ({"exc": httpx.ConnectError("refused")}, "UNREACHABLE"),
])
def test_connect_probe_failures_do_not_tear_down_agent(client, monkeypatch, kw, code):
    _fake_session(monkeypatch, **kw)
    before = api.STATE["agent"]
    r = _connect(client)
    assert r.status_code >= 400 and r.json()["error_code"] == code
    assert api.STATE["agent"] is before


def test_url_only_connect_detects_session_and_uses_configured_token(client, monkeypatch):
    seen = []
    _fake_session(monkeypatch, body={"session_id": "live-7", "phase": "OPEN"}, seen=seen)
    r = client.post("/connect", json={"market_api_url": "https://market.example.edu/"})
    assert r.status_code == 200 and r.json()["session_id"] == "live-7"
    assert api.STATE["settings"].session_id == "live-7"
    assert api.STATE["settings"].market_api_url == "https://market.example.edu"
    assert seen == [{}]                      # no token configured -> no Authorization header


def test_url_only_connect_on_auth_server_asks_for_token(client, monkeypatch):
    _fake_session(monkeypatch, status=401)
    r = client.post("/connect", json={"market_api_url": "http://10.0.0.5:9000"})
    assert r.status_code == 401 and r.json()["error_code"] == "TOKEN_REQUIRED"
    assert not api.STATE["settings"].replay
