"""File-based model registry with an explicit, frozen promotion gate.

Layout under MODELS_PATH:
    nvda-v1/model.joblib, nvda-v1/meta.json, ...
    current.json        -> {"version": "nvda-vN"}   (serving pointer)
    history.jsonl       -> promote / reject / rollback records

Pointer updates are atomic (write temp file + os.replace) so a crash never
leaves a half-written current model. Rejected candidates are kept on disk for
audit but never become current; previous versions remain for rollback.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import joblib

from .data import file_sha256

# ---- Frozen promotion gate ------------------------------------------------
GATE_MIN_TRAIN_ROWS = 500          # enough history for the walk-forward design
GATE_BASELINE_EPS = 0.0            # candidate OOF Brier must not exceed baseline
GATE_INCUMBENT_EPS = 0.002         # tolerated Brier loss vs incumbent on unseen rows
GATE_MIN_INCUMBENT_ROWS = 20       # rows newer than incumbent cutoff needed to compare


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def quality_gate(candidate: dict[str, Any], incumbent: dict[str, Any] | None,
                 incumbent_cmp: dict[str, Any] | None) -> dict[str, Any]:
    """Evaluate the gate. ``candidate`` holds OOF metrics; ``incumbent_cmp`` holds
    candidate vs incumbent Brier on rows the incumbent never trained on."""
    checks = {}
    probs = candidate.get("probs_sample", [])
    checks["finite_probabilities"] = all(
        isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1 for p in probs) and bool(probs)
    checks["min_train_rows"] = candidate["n_train"] >= GATE_MIN_TRAIN_ROWS
    checks["beats_baseline"] = candidate["brier"] <= candidate["baseline_brier"] + GATE_BASELINE_EPS
    if incumbent is None:
        checks["not_worse_than_incumbent"] = True
        inc_note = "no incumbent"
    elif incumbent_cmp is None or incumbent_cmp["n"] < GATE_MIN_INCUMBENT_ROWS:
        # Not enough unseen rows to compare fairly: fall back to recorded OOF Brier.
        checks["not_worse_than_incumbent"] = (
            candidate["brier"] <= incumbent["metrics"]["brier"] + GATE_INCUMBENT_EPS)
        inc_note = "compared recorded OOF Brier (insufficient unseen rows)"
    else:
        checks["not_worse_than_incumbent"] = (
            incumbent_cmp["candidate_brier"] <= incumbent_cmp["incumbent_brier"] + GATE_INCUMBENT_EPS)
        inc_note = f"compared on {incumbent_cmp['n']} rows after incumbent cutoff"
    return {"passed": all(checks.values()), "checks": checks, "incumbent_comparison": inc_note,
            "criteria": {"min_train_rows": GATE_MIN_TRAIN_ROWS,
                         "baseline_eps": GATE_BASELINE_EPS,
                         "incumbent_eps": GATE_INCUMBENT_EPS,
                         "min_incumbent_rows": GATE_MIN_INCUMBENT_ROWS},
            "incumbent_cmp": incumbent_cmp}


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- reading -----------------------------------------------------------
    def current_version(self) -> str | None:
        p = self.root / "current.json"
        return json.loads(p.read_text())["version"] if p.exists() else None

    def meta(self, version: str) -> dict[str, Any]:
        return json.loads((self.root / version / "meta.json").read_text())

    def load(self, version: str | None = None):
        version = version or self.current_version()
        if version is None:
            return None, None
        meta = self.meta(version)
        path = self.root / version / "model.joblib"
        if file_sha256(path) != meta["model_sha256"]:
            raise RuntimeError(f"model hash mismatch for {version}")
        return joblib.load(path), meta

    def versions(self) -> list[str]:
        return sorted((p.name for p in self.root.glob("nvda-v*") if (p / "meta.json").exists()),
                      key=lambda v: int(v.split("v")[-1]))

    def history(self) -> list[dict[str, Any]]:
        p = self.root / "history.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    # ---- writing -----------------------------------------------------------
    def next_version(self) -> str:
        vs = self.versions()
        return f"nvda-v{int(vs[-1].split('v')[-1]) + 1 if vs else 1}"

    def save_candidate(self, predictor, meta: dict[str, Any]) -> dict[str, Any]:
        version = self.next_version()
        d = self.root / version
        d.mkdir(parents=True)
        path = d / "model.joblib"
        joblib.dump(predictor, path)
        meta = {**meta, "model_version": version, "model_path": str(path),
                "model_sha256": file_sha256(path), "created_utc": _now(), "status": "CANDIDATE"}
        _atomic_write(d / "meta.json", json.dumps(meta, indent=2))
        return meta

    def _record(self, rec: dict[str, Any]) -> None:
        with open(self.root / "history.jsonl", "a") as f:
            f.write(json.dumps({"timestamp_utc": _now(), **rec}) + "\n")

    def _set_status(self, version: str, status: str, extra: dict[str, Any]) -> dict[str, Any]:
        meta = {**self.meta(version), "status": status, **extra}
        _atomic_write(self.root / version / "meta.json", json.dumps(meta, indent=2))
        return meta

    def promote(self, version: str, gate: dict[str, Any]) -> dict[str, Any]:
        old = self.current_version()
        meta = self._set_status(version, "PROMOTED", {"gate": gate, "promoted_utc": _now(),
                                                       "previous_version": old})
        _atomic_write(self.root / "current.json", json.dumps({"version": version}))
        self._record({"action": "PROMOTE", "old_version": old, "new_version": version,
                      "new_sha256": meta["model_sha256"], "gate": gate})
        return meta

    def reject(self, version: str, gate: dict[str, Any]) -> dict[str, Any]:
        meta = self._set_status(version, "REJECTED", {"gate": gate})
        self._record({"action": "REJECT", "candidate": version,
                      "serving": self.current_version(), "gate": gate})
        return meta

    def rollback(self) -> str | None:
        """Point serving back at the previously promoted version."""
        cur = self.current_version()
        if cur is None:
            return None
        prev = self.meta(cur).get("previous_version")
        if prev is None:
            return None
        _atomic_write(self.root / "current.json", json.dumps({"version": prev}))
        self._record({"action": "ROLLBACK", "from": cur, "to": prev})
        return prev
