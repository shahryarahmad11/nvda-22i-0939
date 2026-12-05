"""Candidate models, walk-forward evaluation, and the serving predictor.

Served probability = w * model_probability + (1 - w) * baseline_probability,
where baseline is the causal 60-label UP rate and w is chosen on walk-forward
out-of-fold Brier. Daily direction is near a coin flip, so shrinking toward
the base rate protects calibration (the replay score is Brier vs that baseline).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import (BASELINE_CLIP, BASELINE_WINDOW, FEATURE_COLUMNS,
                       baseline_probability, build_dataset, latest_features,
                       make_labels)

# Frozen evaluation design
WF_INITIAL_TRAIN = 500       # first fold trains on ~2 years
WF_TEST_SIZE = 60            # ~one quarter per fold
WF_GAP = 1                   # last train label uses close[t+1]: skip one row
BLEND_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SEED = 42


def make_estimator(family: str):
    if family == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    if family == "hgb":
        return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150,
                                              l2_regularization=1.0, random_state=SEED)
    raise ValueError(family)


def rolling_baseline(y: pd.Series) -> np.ndarray:
    """Causal baseline for each row t: UP rate of labels known at t.

    Label y[t-1] matures at close t, so at row t the known labels are
    y[0..t-1]. Returns NaN where no label is known yet.
    """
    known = y.shift(1)
    rate = known.rolling(BASELINE_WINDOW, min_periods=1).mean()
    return np.clip(rate.to_numpy(float), *BASELINE_CLIP)


def metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.asarray(p, float); y = np.asarray(y, int)
    out = {"brier": float(np.mean((p - y) ** 2)),
           "accuracy": float(accuracy_score(y, p > 0.5)),
           "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
           "n": int(len(y)), "coverage": 1.0}
    if len(set(y)) == 2:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, p > 0.5))
    return out


@dataclass
class WalkForwardResult:
    dates: pd.Series
    y: np.ndarray
    baseline: np.ndarray
    raw: dict[str, np.ndarray] = field(default_factory=dict)   # family -> OOF model prob
    folds: int = 0


def walk_forward(bars: pd.DataFrame, families=("logreg", "hgb")) -> WalkForwardResult:
    """Expanding-window, past-only evaluation with a 1-row gap."""
    X, y, dates = build_dataset(bars)
    # baseline aligned to dataset rows (computed on the full label series)
    yfull = make_labels(bars)
    base_full = pd.Series(rolling_baseline(yfull), index=bars.index)
    date_to_idx = pd.Series(bars.index, index=bars["date"])
    base = base_full.loc[date_to_idx[dates].to_numpy()].to_numpy()

    n = len(X)
    test_rows = np.arange(WF_INITIAL_TRAIN + WF_GAP, n)
    res = WalkForwardResult(dates=dates.iloc[test_rows].reset_index(drop=True),
                            y=y.iloc[test_rows].to_numpy(), baseline=base[test_rows])
    for fam in families:
        oof = np.full(n, np.nan)
        start = WF_INITIAL_TRAIN + WF_GAP
        k = 0
        while start < n:
            stop = min(start + WF_TEST_SIZE, n)
            tr_end = start - WF_GAP
            est = make_estimator(fam).fit(X.iloc[:tr_end], y.iloc[:tr_end])
            oof[start:stop] = est.predict_proba(X.iloc[start:stop])[:, 1]
            start = stop; k += 1
        res.raw[fam] = oof[test_rows]
        res.folds = k
    return res


def choose_candidate(wf: WalkForwardResult) -> dict[str, Any]:
    """Pick family and blend weight with the lowest out-of-fold Brier."""
    table = {"baseline": metrics(wf.baseline, wf.y)}
    best = {"family": "baseline", "blend_w": 0.0, "probs": wf.baseline, **table["baseline"]}
    for fam, raw in wf.raw.items():
        for w in BLEND_GRID:
            p = w * raw + (1 - w) * wf.baseline
            m = metrics(p, wf.y)
            table[f"{fam}_w{w}"] = m
            if m["brier"] < best["brier"] - 1e-12:
                best = {"family": fam, "blend_w": w, "probs": p, **m}
    best["table"] = table
    best["baseline_brier"] = table["baseline"]["brier"]
    return best


class Predictor:
    """Serializable serving model: fitted estimator + blend policy."""

    def __init__(self, family: str, blend_w: float, estimator=None):
        self.family = family
        self.blend_w = float(blend_w)
        self.estimator = estimator
        self.feature_columns = list(FEATURE_COLUMNS)

    @classmethod
    def fit(cls, bars: pd.DataFrame, family: str, blend_w: float) -> "Predictor":
        est = None
        if family != "baseline" and blend_w > 0:
            X, y, _ = build_dataset(bars)
            est = make_estimator(family).fit(X, y)
        return cls(family, blend_w, est)

    def predict_proba(self, bars: pd.DataFrame) -> tuple[float | None, dict[str, Any]]:
        """P(UP) for the session after the last bar of ``bars`` (validated,
        sorted). Returns (None, info) when unsafe (insufficient data)."""
        base = baseline_probability(make_labels(bars))
        info: dict[str, Any] = {"baseline": base, "family": self.family, "blend_w": self.blend_w}
        if base is None:
            info["reason"] = "INSUFFICIENT_DATA"
            return None, info
        if self.estimator is None or self.blend_w == 0:
            return base, info
        row = latest_features(bars)
        if row is None:
            info["reason"] = "INSUFFICIENT_DATA"
            return None, info
        raw = float(self.estimator.predict_proba(row[self.feature_columns])[:, 1][0])
        p = self.blend_w * raw + (1 - self.blend_w) * base
        info["model_raw"] = raw
        if not np.isfinite(p):
            info["reason"] = "MODEL_ERROR"
            return None, info
        return float(np.clip(p, 0.0, 1.0)), info
