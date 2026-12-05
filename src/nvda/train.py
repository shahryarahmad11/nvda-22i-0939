"""Training pipeline: validate -> walk-forward evaluate -> fit -> MLflow -> gate -> promote/reject.

CLI (``make train``):
    python -m nvda.train --data data/nvda.csv [--models /models] [--trigger manual]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import canonical_sha256, df_to_bars, load_dev_csv, validate_bars
from .drift import CURRENT_WINDOW, DRIFT_FEATURES
from .features import build_dataset, build_features, label_cutoff
from .model import Predictor, choose_candidate, walk_forward
from .registry import Registry, quality_gate

EXPERIMENT = "nvda-direction"


def _git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.environ.get("GIT_SHA")


def _incumbent_comparison(reg: Registry, bars: pd.DataFrame, wf, cand_probs) -> tuple[dict | None, dict | None]:
    """Candidate OOF vs incumbent predictions on rows the incumbent never saw."""
    cur = reg.current_version()
    if cur is None:
        return None, None
    inc_model, inc_meta = reg.load(cur)
    cutoff = inc_meta["trained_through"]
    mask = (wf.dates > cutoff).to_numpy()
    if mask.sum() == 0:
        return inc_meta, {"n": 0}
    inc_p = []
    date_idx = {d: i for i, d in enumerate(bars["date"])}
    for d in wf.dates[mask]:
        p, _ = inc_model.predict_proba(bars.iloc[: date_idx[d] + 1])
        inc_p.append(np.nan if p is None else p)
    inc_p = np.array(inc_p); y = wf.y[mask]; cp = cand_probs[mask]
    ok = np.isfinite(inc_p)
    return inc_meta, {"n": int(ok.sum()),
                      "candidate_brier": float(np.mean((cp[ok] - y[ok]) ** 2)) if ok.any() else None,
                      "incumbent_brier": float(np.mean((inc_p[ok] - y[ok]) ** 2)) if ok.any() else None,
                      "incumbent_version": cur}


def train(bars: pd.DataFrame, models_dir: str | Path, *, trigger: str = "manual",
          data_version: str | None = None, raw_bars: list | None = None,
          force_reject: bool = False, ignore_incumbent: bool = False) -> dict[str, Any]:
    """Train a candidate on validated ``bars`` and run the promotion gate.

    ``force_reject`` exists only for tests/demo of the rejection path: it
    corrupts the candidate's sampled probabilities so the gate must fail.
    """
    reg = Registry(models_dir)
    data_sha = canonical_sha256(raw_bars if raw_bars is not None else df_to_bars(bars))
    X, y, dates = build_dataset(bars)
    wf = walk_forward(bars)
    best = choose_candidate(wf)
    predictor = Predictor.fit(bars, best["family"], best["blend_w"])
    trained_through = label_cutoff(bars)

    feats = build_features(bars)
    ref_all = feats[DRIFT_FEATURES].dropna()
    reference = ref_all.iloc[:-CURRENT_WINDOW].tail(750)   # exclude the latest window
    probs = best["probs"]
    meta = {
        "family": best["family"], "blend_w": best["blend_w"],
        "trained_through": trained_through, "n_train": int(len(X)),
        "data_sha256": data_sha, "data_version": data_version, "git_sha": _git_rev(),
        "trigger": trigger,
        "metrics": {k: best[k] for k in ("brier", "accuracy", "balanced_accuracy", "log_loss", "coverage", "n") if k in best},
        "baseline_brier": best["baseline_brier"], "wf_folds": wf.folds,
        "candidates": best["table"],
        "reference": {"up_rate": float(y.mean()), "brier": best["brier"],
                      "features": reference.round(8).to_dict(orient="list"),
                      "probs": [round(float(p), 6) for p in probs[-250:]]},
    }

    cand_eval = {"brier": best["brier"], "baseline_brier": best["baseline_brier"],
                 "n_train": int(len(X)),
                 "probs_sample": [float(p) for p in probs[-250:]]}
    if force_reject:
        cand_eval["probs_sample"] = [float("nan")]
    # An incumbent trained past the visible data cannot be compared (or served)
    # without leaking the future; the gate then judges the candidate on its own.
    inc_meta, inc_cmp = (None, None) if ignore_incumbent else _incumbent_comparison(reg, bars, wf, probs)
    gate = quality_gate(cand_eval, inc_meta, inc_cmp)

    meta = reg.save_candidate(predictor, meta)
    version = meta["model_version"]
    run_id = _log_mlflow(meta, gate, best)
    meta["mlflow_run_id"] = run_id
    if gate["passed"]:
        meta = reg.promote(version, {**gate, "mlflow_run_id": run_id})
    else:
        meta = reg.reject(version, {**gate, "mlflow_run_id": run_id})
    meta["mlflow_run_id"] = run_id
    _write_manifest(reg, models_dir)
    return {"version": version, "status": meta["status"], "gate": gate, "meta": meta,
            "serving": reg.current_version()}


def _log_mlflow(meta: dict[str, Any], gate: dict[str, Any], best: dict[str, Any]) -> str | None:
    try:
        import mlflow
    except ImportError:
        return None
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"file:{Path('mlruns').resolve()}")
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=meta["model_version"]) as run:
            mlflow.log_params({"family": meta["family"], "blend_w": meta["blend_w"],
                               "trained_through": meta["trained_through"],
                               "n_train": meta["n_train"], "wf_folds": meta["wf_folds"],
                               "trigger": meta["trigger"]})
            mlflow.log_metrics({f"oof_{k}": v for k, v in meta["metrics"].items()
                                if isinstance(v, (int, float))})
            mlflow.log_metric("oof_baseline_brier", meta["baseline_brier"])
            for name, m in best["table"].items():
                mlflow.log_metric(f"cand_{name}_brier", m["brier"])
            mlflow.set_tags({"model_version": meta["model_version"],
                             "model_sha256": meta["model_sha256"],
                             "data_sha256": meta["data_sha256"] or "",
                             "data_version": meta["data_version"] or "",
                             "git_sha": meta["git_sha"] or "",
                             "gate_passed": str(gate["passed"]),
                             "decision": "PROMOTE" if gate["passed"] else "REJECT"})
            mlflow.log_artifact(meta["model_path"], artifact_path="model")
            mlflow.log_dict(gate, "gate.json")
            return run.info.run_id
    except Exception as e:  # tracking must never block training/serving
        print(f"[mlflow] logging failed: {e}", file=sys.stderr)
        return None


def _write_manifest(reg: Registry, models_dir) -> None:
    """evidence/model_manifest.json: serving model identity + lineage."""
    cur = reg.current_version()
    out = Path(os.environ.get("EVIDENCE_PATH", "evidence")) / "model_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if cur is None:
        return
    m = reg.meta(cur)
    out.write_text(json.dumps({
        "model_version": cur, "model_path": m["model_path"], "model_sha256": m["model_sha256"],
        "family": m["family"], "blend_w": m["blend_w"], "trained_through": m["trained_through"],
        "data_sha256": m["data_sha256"], "data_version": m["data_version"],
        "mlflow_run_id": m.get("gate", {}).get("mlflow_run_id"),
        "validation_metrics": m["metrics"], "baseline_brier": m["baseline_brier"],
        "gate": {k: m["gate"][k] for k in ("passed", "checks", "criteria")},
        "history": reg.history(),
    }, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--models", default=os.environ.get("MODELS_PATH", "models"))
    ap.add_argument("--trigger", default="manual")
    ap.add_argument("--data-version", default=None)
    ap.add_argument("--force-reject", action="store_true",
                    help="demo the rejection path (candidate is never promoted)")
    a = ap.parse_args()
    raw = df_to_bars(load_dev_csv(a.data))
    rep = validate_bars(raw)
    if rep.n_invalid:
        print(json.dumps({"validation": rep.summary()}, indent=2))
    res = train(rep.valid, a.models, trigger=a.trigger, data_version=a.data_version,
                raw_bars=raw, force_reject=a.force_reject)
    m = res["meta"]
    print(json.dumps({"version": res["version"], "status": res["status"], "serving": res["serving"],
                      "family": m["family"], "blend_w": m["blend_w"],
                      "trained_through": m["trained_through"], "oof": m["metrics"],
                      "baseline_brier": m["baseline_brier"], "gate": res["gate"]["checks"],
                      "mlflow_run_id": m.get("mlflow_run_id")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
