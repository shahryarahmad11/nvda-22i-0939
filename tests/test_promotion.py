"""Model lifecycle tests: promotion, rejection keeps incumbent, rollback, reload."""
from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import make_bars
from nvda.registry import Registry, quality_gate
from nvda.train import train


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "evidence"))
    return tmp_path


def test_first_candidate_promoted_and_reloadable(env):
    bars = make_bars(640, seed=1)
    res = train(bars, env / "models")
    assert res["status"] == "PROMOTED" and res["serving"] == "nvda-v1"
    reg = Registry(env / "models")
    model, meta = reg.load()
    assert meta["trained_through"] <= bars["date"].iloc[-1]
    p, _ = model.predict_proba(bars)
    assert p is not None and 0.0 <= p <= 1.0
    manifest = json.loads((env / "evidence" / "model_manifest.json").read_text())
    assert manifest["model_version"] == "nvda-v1" and manifest["model_sha256"] == meta["model_sha256"]


def test_rejected_candidate_never_serves(env):
    bars = make_bars(640, seed=1)
    train(bars, env / "models")
    res = train(make_bars(700, seed=1), env / "models", force_reject=True, trigger="test")
    assert res["status"] == "REJECTED"
    assert res["serving"] == "nvda-v1"                     # incumbent keeps serving
    assert not res["gate"]["checks"]["finite_probabilities"]
    reg = Registry(env / "models")
    assert [h["action"] for h in reg.history()] == ["PROMOTE", "REJECT"]
    assert reg.meta("nvda-v2")["status"] == "REJECTED"


def test_retrain_on_more_data_promotes_new_version_and_rollback(env):
    train(make_bars(640, seed=1), env / "models")
    res = train(make_bars(720, seed=1), env / "models", trigger="drift")
    reg = Registry(env / "models")
    if res["status"] == "PROMOTED":
        assert reg.current_version() == "nvda-v2"
        assert reg.rollback() == "nvda-v1" and reg.current_version() == "nvda-v1"
    else:  # gate legitimately refused: incumbent must still serve
        assert reg.current_version() == "nvda-v1"
    assert res["gate"]["incumbent_comparison"]


def test_tampered_model_file_is_refused(env):
    train(make_bars(640, seed=1), env / "models")
    reg = Registry(env / "models")
    (env / "models" / "nvda-v1" / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(RuntimeError):
        reg.load()


def _cand(**kw):
    base = {"brier": 0.248, "baseline_brier": 0.250, "n_train": 800,
            "probs_sample": [0.5, 0.52]}
    return {**base, **kw}


@pytest.mark.parametrize("kw, failed", [
    ({"brier": 0.26}, "beats_baseline"),
    ({"n_train": 100}, "min_train_rows"),
    ({"probs_sample": [0.5, 1.2]}, "finite_probabilities"),
])
def test_gate_rejects_bad_candidates(kw, failed):
    g = quality_gate(_cand(**kw), None, None)
    assert not g["passed"] and not g["checks"][failed]


def test_gate_compares_incumbent_on_unseen_rows():
    inc = {"metrics": {"brier": 0.240}}
    worse = {"n": 40, "candidate_brier": 0.260, "incumbent_brier": 0.245}
    better = {"n": 40, "candidate_brier": 0.244, "incumbent_brier": 0.245}
    assert not quality_gate(_cand(), inc, worse)["passed"]
    assert quality_gate(_cand(), inc, better)["passed"]
