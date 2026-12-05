"""Agent tests against our contract mock: prediction contract, idempotence,
restart safety, malformed data, event mismatch, transient retry, retraining,
offline isolation, config."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import make_bars
from nvda.agent import Agent
from nvda.client import MarketClient
from nvda.config import ConfigError, load_settings

ROOT = Path(__file__).resolve().parents[1]
WARMUP = 640


def _mock(tmp_path, monkeypatch, scenario=""):
    csv = tmp_path / "bars.csv"
    make_bars(720, seed=7).to_csv(csv, index=False)
    for k, v in {"MOCK_CSV": str(csv), "MOCK_WARMUP": str(WARMUP), "MOCK_EVENTS": "30",
                 "MOCK_SCENARIO": scenario, "MOCK_TOKEN": "t0k", "MOCK_SESSION_ID": "demo-01",
                 "AUTO_ADVANCE_SECONDS": "0"}.items():
        monkeypatch.setenv(k, v)
    sys.path.insert(0, str(ROOT))
    import mock_market.server as server
    server = importlib.reload(server)
    return server, TestClient(server.app)


def _agent(tmp_path, monkeypatch, tc, state="state"):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "evidence"))
    s = load_settings({"ROLL_NO": "22I-0939", "DATA_MODE": "replay", "MARKET_API_URL": "http://testserver",
                       "MARKET_API_TOKEN": "t0k", "SESSION_ID": "demo-01", "POLL_SECONDS": "1",
                       "EVIDENCE_PATH": str(tmp_path / "evidence"), "STATE_PATH": str(tmp_path / state),
                       "MODELS_PATH": str(tmp_path / "models")})
    return Agent(s, client=MarketClient("http://testserver", "t0k", http=tc))


def _events(tmp_path):
    p = tmp_path / "evidence" / "agent_events.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


REQUIRED = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
            "status", "direction", "probability_up", "model_version", "model_sha256",
            "trained_through", "data_sha256", "drift_detected", "reason_code"}


def test_full_event_contract_and_idempotence(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch)
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once()                                    # WAITING: bootstrap model
    assert a.model is not None
    tc.post("/admin/advance")
    a.poll_once()                                    # OPEN evt-0001
    p = a.latest_prediction
    assert set(p) == REQUIRED and p["status"] == "PREDICTED" and p["reason_code"] == "OK"
    assert 0 <= p["probability_up"] <= 1
    assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert p["trained_through"] <= p["as_of"] < p["target_date"]
    assert len(p["model_sha256"]) == 64 and len(p["data_sha256"]) == 64
    assert a.status["last_receipt_id"]
    a.poll_once(); a.poll_once()                     # repeated polls: not a new day
    assert tc.get("/admin/state").json()["accepted_predictions"] == 1
    acts = [e["action"] for e in _events(tmp_path)]
    for x in ("FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT"):
        assert x in acts


def test_restart_does_not_change_accepted_decision(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch)
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once(); tc.post("/admin/advance"); a.poll_once()
    first = a.store.submission("demo-01", "evt-0001")
    b = _agent(tmp_path, monkeypatch, tc)            # "restarted" process, same volumes
    assert b.process_event(tc.get("/v1/session", headers={"Authorization": "Bearer t0k"}).json()) \
        == "already_accepted"
    assert b.store.submission("demo-01", "evt-0001")["payload_text"] == first["payload_text"]


def test_pending_payload_is_resent_identically(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch)
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once(); tc.post("/admin/advance")
    sess = a.client.session()
    payload = {"schema_version": "1.0", "roll_no": "22I-0939", "session_id": "demo-01",
               "event_id": sess["event_id"], "symbol": "NVDA", "as_of": sess["as_of"],
               "target_date": sess["next_session"], "status": "PREDICTED", "direction": "UP",
               "probability_up": 0.55, "model_version": "nvda-v1", "model_sha256": "0" * 64,
               "trained_through": sess["as_of"], "data_sha256": "1" * 64, "drift_detected": False,
               "reason_code": "OK"}
    a.store.save_pending(payload, "2026-01-01T00:00:00Z")    # crash after persist, before send
    assert a.process_event(sess) == "recovered"
    sub = a.store.submission("demo-01", sess["event_id"])
    assert sub["status"] == "ACCEPTED" and sub["payload"]["probability_up"] == 0.55


def test_malformed_latest_bar_abstains_and_counts(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch, "malformed")
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once()
    for _ in range(3):
        tc.post("/admin/advance"); a.poll_once()
    sub = a.store.submission("demo-01", "evt-0003")
    assert sub["payload"]["status"] == "ABSTAINED" and sub["payload"]["reason_code"] == "INVALID_DATA"
    assert sub["payload"]["probability_up"] is None and sub["payload"]["direction"] is None
    assert sub["status"] == "ACCEPTED"
    raw = list((tmp_path / "evidence" / "raw").glob("evt-0003_*.json"))
    assert raw and json.loads(raw[0].read_text())[-1]["volume"] == -5   # original preserved
    tc.post("/admin/advance"); a.poll_once()                            # repaired next event
    assert a.store.submission("demo-01", "evt-0004")["payload"]["status"] == "PREDICTED"


def test_event_mismatch_discarded_then_reprocessed(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch, "mismatch")
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once(); tc.post("/admin/advance"); a.poll_once(); tc.post("/admin/advance")
    assert a.process_event(a.client.session()) == "mismatch"
    assert a.store.submission("demo-01", "evt-0002") is None
    a.poll_once()
    assert a.store.submission("demo-01", "evt-0002")["status"] == "ACCEPTED"


def test_transient_503_retried_with_same_payload(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch, "flaky")
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once(); tc.post("/admin/advance"); a.poll_once()
    assert a.store.submission("demo-01", "evt-0001")["status"] == "ACCEPTED"


def test_conflicting_second_submission_is_409(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch)
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once(); tc.post("/admin/advance"); a.poll_once()
    p = dict(a.store.submission("demo-01", "evt-0001")["payload"]); p["probability_up"] = 0.01
    r = a.client.submit_prediction(json.dumps(p), None)
    assert r.http_status == 409 and not r.ok


def test_drift_alert_triggers_retrain_and_gate(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch)
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once(); tc.post("/admin/advance"); a.poll_once()
    a.store.set("retrain_pending", {"trigger": ["feature:ret_1"], "event_id": "evt-0001"})
    a.maybe_retrain(a.store.load_history(), "evt-0001", block=True)
    acts = [e["action"] for e in _events(tmp_path)]
    assert "RETRAIN_REQUESTED" in acts and "QUALITY_CHECK" in acts
    assert ("PROMOTE" in acts) or ("REJECT" in acts)
    assert a.store.get("retrain_pending") is None


def test_retrain_blocked_when_insufficient_labels(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch)
    a = _agent(tmp_path, monkeypatch, tc)
    a.store.set("retrain_pending", {"trigger": ["label_shift"]})
    a.maybe_retrain(make_bars(100), None)
    ev = [e for e in _events(tmp_path) if e["action"] == "RETRAIN_REQUESTED"]
    assert ev[-1]["outcome"] == "BLOCKED" and a.store.get("retrain_pending")


def test_offline_mode_never_builds_a_client(tmp_path, monkeypatch):
    csv = tmp_path / "nvda.csv"; make_bars(640, seed=3).to_csv(csv, index=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "evidence"))
    s = load_settings({"ROLL_NO": "22I-0939", "DATA_MODE": "offline", "DATASET_PATH": str(csv),
                       "EVIDENCE_PATH": str(tmp_path / "evidence"), "STATE_PATH": str(tmp_path / "s"),
                       "MODELS_PATH": str(tmp_path / "m")})
    a = Agent(s)
    assert a.client is None
    a._stop.set(); a.run_offline()
    assert a.latest_prediction["status"] == "PREDICTED" and a.model is not None


def test_replay_requires_credentials():
    with pytest.raises(ConfigError):
        load_settings({"ROLL_NO": "22I-0939", "DATA_MODE": "replay"})
    with pytest.raises(ConfigError):
        load_settings({"ROLL_NO": "22I-0939", "DATA_MODE": "replay", "MARKET_API_URL": "http://x/v1",
                       "MARKET_API_TOKEN": "t", "SESSION_ID": "s"})
    assert load_settings({"ROLL_NO": "00I-0001"}).roll_no == "00I-0001"   # leading zeros kept


def test_model_trained_past_session_data_is_retrained_on_visible_history(tmp_path, monkeypatch):
    """Real-life: the stored model is newer than the replay's as_of -> no leakage."""
    from nvda.train import train
    server, tc = _mock(tmp_path, monkeypatch)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "evidence"))
    train(make_bars(720, seed=7), tmp_path / "models")        # trained through the full series
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once()                                              # WAITING: warm-up = 640 rows
    warm_last = make_bars(720, seed=7)["date"].iloc[WARMUP - 1]
    assert a.model_meta["trained_through"] <= warm_last
    tc.post("/admin/advance"); a.poll_once()
    p = a.latest_prediction
    assert p["status"] == "PREDICTED" and p["trained_through"] <= p["as_of"]
    assert any(e["outcome"] == "MODEL_AHEAD_OF_DATA" for e in _events(tmp_path))


def test_pending_payload_receipt_recovered_after_close(tmp_path, monkeypatch):
    server, tc = _mock(tmp_path, monkeypatch)
    a = _agent(tmp_path, monkeypatch, tc)
    a.poll_once(); tc.post("/admin/advance"); a.poll_once()
    sub = a.store.submission("demo-01", "evt-0001")
    # simulate: server accepted, but our side lost the receipt (timeout)
    a.store.mark_submission("demo-01", "evt-0001", "PENDING", "2026-01-01T00:00:00Z")
    tc.post("/admin/close"); a.poll_once()
    rec = a.store.submission("demo-01", "evt-0001")
    assert rec["status"] == "ACCEPTED" and rec["payload_text"] == sub["payload_text"]
    assert any(e["outcome"] == "RECEIPT_RECOVERED_AFTER_CLOSE" for e in _events(tmp_path))
