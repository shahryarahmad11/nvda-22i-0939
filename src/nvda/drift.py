"""Drift / bias detection, following the course monitoring cycle:

    reference distribution ─┐
                            ├─> statistical comparison -> drift score -> alert policy
    current distribution  ──┘

Data quality is checked *before* this module (``nvda.data.validate_bars``);
malformed rows never reach it, so a data-quality failure is never reported
as drift.

Drift types monitored (lecture taxonomy):
  * data drift / covariate shift  P(X)   : PSI + two-sample KS per feature,
                                            domain-classifier ROC-AUC (multivariate)
  * label shift                   P(Y)   : chi-square on UP/DOWN counts (matured labels)
  * prediction shift              P(Ŷ)   : PSI of served probabilities (monitor only)
  * performance shift   R_t(f) > R_0(f)  : rolling Brier on matured predictions
                                            (proxy for concept drift P(Y|X))

Reference: the *training window of the serving model* (fixed reference,
refreshed when a new model is promoted).  Current: the most recent
``CURRENT_WINDOW`` sessions.  All thresholds are frozen constants here and
justified in DECISIONS.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------- #
# Frozen policy constants
# --------------------------------------------------------------------------- #
DRIFT_FEATURES = ["ret_1", "range_rel", "body_rel", "volume_ratio_120"]
CURRENT_WINDOW = 20          # ~ one trading month of sessions
MIN_CURRENT = 20             # below this, data drift is not evaluated

PSI_BINS = 10                # reference-quantile bins
PSI_EPS = 1e-4               # zero-frequency floor (PSI is undefined at 0)
PSI_MIN_PER_BIN = 5          # cap bins so each expects >= 5 current rows
PSI_NULL_Q = 0.99            # PSI alert = max(0.25, 99th pct of the no-drift null)
PSI_WARN = 0.10              # 0.10-0.25 "investigate"
PSI_ALERT = 0.25             # > 0.25 "substantial change"
KS_ALPHA = 0.05              # Bonferroni-corrected across DRIFT_FEATURES

DOMAIN_AUC_ALERT = 0.85      # between "stronger" (0.75-0.90) and "highly distinguishable"; 0.75 gave 14% alarms on NVDA history
DOMAIN_CV_FOLDS = 5

LABEL_MIN = 30               # matured labels required for label-shift test
LABEL_ALPHA = 0.05

PERF_MIN = 20                # matured predictions required for performance test
PERF_WINDOW = 40
PERF_MARGIN = 0.02           # Brier degradation tolerated vs reference


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def psi_from_proportions(expected: np.ndarray, actual: np.ndarray,
                         eps: float = PSI_EPS) -> float:
    """PSI = sum((A_i - E_i) * ln(A_i / E_i)) over bin/category proportions.

    Zero proportions are floored at ``eps`` and renormalised (PSI is
    undefined at 0). Use directly for categorical data.
    """
    e = np.clip(np.asarray(expected, float), eps, None); e /= e.sum()
    a = np.clip(np.asarray(actual, float), eps, None); a /= a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def psi(reference: np.ndarray, current: np.ndarray, bins: int = PSI_BINS,
        eps: float = PSI_EPS) -> float:
    """PSI for a *numeric* feature, using reference-quantile bins.

    Small-sample handling (lecture: PSI is sensitive to bin definition and
    zero frequencies): the number of bins is capped so each holds >= 5
    expected current observations, and counts get +0.5 (Laplace/Jeffreys)
    smoothing so an empty bin cannot explode the index.
    """
    ref = np.asarray(reference, float)
    cur = np.asarray(current, float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    k = int(max(2, min(bins, cur.size // PSI_MIN_PER_BIN)))
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, k + 1))[1:-1])
    ce = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=edges.size + 1) + 0.5
    ca = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=edges.size + 1) + 0.5
    return psi_from_proportions(ce / ce.sum(), ca / ca.sum(), eps)


def psi_threshold(n_ref: int, n_cur: int, bins: int = PSI_BINS) -> float:
    """Sample-size-aware PSI alert threshold.

    Under H0, PSI ~ chi2(k-1) * (1/n_cur + 1/n_ref) asymptotically, so for
    small current windows the 0.25 rule of thumb is inside the noise. Use the
    99th percentile of that null, never below the industry 0.25.
    """
    k = int(max(2, min(bins, n_cur // PSI_MIN_PER_BIN)))
    null_q = stats.chi2.ppf(PSI_NULL_Q, k - 1) * (1.0 / n_cur + 1.0 / n_ref)
    return float(max(PSI_ALERT, null_q))


def ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    r = np.asarray(reference, float); c = np.asarray(current, float)
    res = stats.ks_2samp(r[np.isfinite(r)], c[np.isfinite(c)])
    return float(res.statistic), float(res.pvalue)


def domain_classifier_auc(reference: pd.DataFrame, current: pd.DataFrame,
                          seed: int = 0) -> float:
    """Cross-validated ROC-AUC of a classifier separating reference (z=0)
    from current (z=1) rows; ~0.5 means indistinguishable."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    X = pd.concat([reference, current], ignore_index=True).to_numpy(float)
    z = np.r_[np.zeros(len(reference)), np.ones(len(current))]
    folds = min(DOMAIN_CV_FOLDS, len(current))
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(class_weight="balanced", max_iter=1000))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, z, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(z, p))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, float); y = np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
@dataclass
class DriftReport:
    evaluated: bool
    data_drift: bool = False
    label_shift: bool = False
    performance_drift: bool = False
    prediction_shift_warn: bool = False
    features: dict[str, dict[str, float]] = field(default_factory=dict)
    domain_auc: float | None = None
    label: dict[str, Any] = field(default_factory=dict)
    performance: dict[str, Any] = field(default_factory=dict)
    prediction: dict[str, Any] = field(default_factory=dict)
    window: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    @property
    def actionable(self) -> bool:
        """Any alert that must trigger retraining."""
        return self.data_drift or self.label_shift or self.performance_drift

    @property
    def statistic(self) -> float | None:
        """Headline drift score: max feature PSI."""
        vals = [f["psi"] for f in self.features.values() if np.isfinite(f["psi"])]
        return max(vals) if vals else None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["actionable"] = self.actionable
        d["statistic"] = self.statistic
        d["thresholds"] = {
            "psi_alert": PSI_ALERT, "psi_warn": PSI_WARN,
            "ks_alpha_bonferroni": KS_ALPHA / len(DRIFT_FEATURES),
            "domain_auc_alert": DOMAIN_AUC_ALERT, "label_alpha": LABEL_ALPHA,
            "perf_margin": PERF_MARGIN,
        }
        return _jsonable(d)


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def check_drift(reference_features: pd.DataFrame,
                current_features: pd.DataFrame,
                *,
                reference_up_rate: float | None = None,
                matured: pd.DataFrame | None = None,
                reference_brier: float | None = None,
                reference_probs: np.ndarray | None = None,
                served_probs: np.ndarray | None = None) -> DriftReport:
    """Run all detectors.

    reference_features / current_features: feature frames (only validated
        rows); the current window is the last CURRENT_WINDOW rows of
        ``current_features`` that are not in the reference period.
    matured: frame with columns ``probability_up`` and ``y`` for served
        predictions whose outcome is now known (performance + label shift).
    """
    cur = current_features[DRIFT_FEATURES].dropna().tail(CURRENT_WINDOW)
    ref = reference_features[DRIFT_FEATURES].dropna()
    rep = DriftReport(evaluated=len(cur) >= MIN_CURRENT and len(ref) >= 2 * MIN_CURRENT)
    rep.window = {"current_n": len(cur), "reference_n": len(ref),
                  "current_window": CURRENT_WINDOW, "min_current": MIN_CURRENT}

    # ---- data drift (univariate + multivariate) ----------------------------
    if rep.evaluated:
        alpha = KS_ALPHA / len(DRIFT_FEATURES)
        thr = psi_threshold(len(ref), len(cur))
        rep.window["psi_alert_threshold"] = thr
        for col in DRIFT_FEATURES:
            p_val = psi(ref[col].to_numpy(), cur[col].to_numpy())
            d, pv = ks(ref[col].to_numpy(), cur[col].to_numpy())
            alert = p_val > thr and pv < alpha
            rep.features[col] = {"psi": p_val, "ks_d": d, "ks_p": pv, "alert": alert}
            if alert:
                rep.data_drift = True
                rep.reasons.append(f"feature:{col}")
        rep.domain_auc = domain_classifier_auc(ref, cur)
        if rep.domain_auc > DOMAIN_AUC_ALERT:
            rep.data_drift = True
            rep.reasons.append("domain_classifier")
    else:
        rep.reasons.append("insufficient_current_window")

    # ---- label shift + performance shift (need matured outcomes) -----------
    if matured is not None and len(matured):
        y = matured["y"].to_numpy(int)
        rep.label = {"n": int(len(y)), "min_n": LABEL_MIN}
        if reference_up_rate is not None and len(y) >= LABEL_MIN:
            up = int(y.sum()); n = len(y)
            exp = np.array([reference_up_rate, 1 - reference_up_rate]) * n
            chi2, pv = stats.chisquare([up, n - up], f_exp=exp)
            rep.label.update({"up_rate": up / n, "reference_up_rate": reference_up_rate,
                              "chi2": chi2, "p": pv})
            if pv < LABEL_ALPHA:
                rep.label_shift = True
                rep.reasons.append("label_shift")

        m = matured.dropna(subset=["probability_up"]).tail(PERF_WINDOW)
        rep.performance = {"n": int(len(m)), "min_n": PERF_MIN}
        if reference_brier is not None and len(m) >= PERF_MIN:
            b = brier(m["probability_up"], m["y"])
            rep.performance.update({"brier": b, "reference_brier": reference_brier,
                                    "margin": PERF_MARGIN})
            if b > reference_brier + PERF_MARGIN:
                rep.performance_drift = True
                rep.reasons.append("performance_drift")

    # ---- prediction shift (monitoring only; no labels needed) --------------
    if reference_probs is not None and served_probs is not None and len(served_probs) >= MIN_CURRENT:
        pp = psi(reference_probs, served_probs)
        rep.prediction = {"psi": pp, "n": int(len(served_probs))}
        rep.prediction_shift_warn = pp > PSI_ALERT

    return rep
