"""Drift detector tests: no alarm on same distribution, alarms on shifts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nvda.drift import (DRIFT_FEATURES, MIN_CURRENT, PSI_ALERT, check_drift,
                        domain_classifier_auc, psi, psi_from_proportions)


def feats(n, seed, ret_scale=0.02, vol_mult=1.0, ret_shift=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "ret_1": rng.normal(ret_shift, ret_scale, n),
        "range_rel": np.abs(rng.normal(0, ret_scale, n)) + 0.005,
        "body_rel": rng.normal(0, ret_scale / 2, n),
        "volume_ratio_120": rng.lognormal(0, 0.3, n) * vol_mult,
    })


def test_psi_textbook_example():
    # lecture example (categorical income): E=(0.5,0.3,0.2) A=(0.2,0.3,0.5)
    # PSI = (-0.3)ln(0.4) + (0.3)ln(2.5) ~ 0.55
    assert psi_from_proportions([0.5, 0.3, 0.2], [0.2, 0.3, 0.5]) == pytest.approx(0.5498, abs=1e-3)


def test_numeric_psi_equal_mass_bins():
    # continuous data: quantile bins give ~equal reference mass, and a 1-sd
    # mean shift is "substantial" (> 0.25) while resampling noise is "stable" (< 0.1)
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=2000)) < 0.1
    assert psi(ref, rng.normal(1.0, 1.0, 2000)) > PSI_ALERT


def test_psi_zero_for_identical_and_handles_empty_bins():
    x = np.random.default_rng(0).normal(size=1000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert np.isfinite(psi(x, np.full(100, 99.0)))   # all mass in one end bin


def test_no_drift_on_same_distribution():
    rep = check_drift(feats(800, 1), feats(60, 2))
    assert rep.evaluated
    assert not rep.data_drift, rep.to_dict()
    assert rep.domain_auc < 0.85


@pytest.mark.parametrize("kw, feature", [
    ({"ret_scale": 0.06}, "ret_1"),            # volatility regime x3
    ({"vol_mult": 4.0}, "volume_ratio_120"),   # volume regime x4
])
def test_detects_shift(kw, feature):
    rep = check_drift(feats(800, 1), feats(60, 3, **kw))
    assert rep.data_drift and rep.actionable
    # a volatility regime is caught via range_rel and/or ret_1; volume via volume_ratio_120
    assert any(f["alert"] for f in rep.features.values())
    assert rep.features[feature]["psi"] > PSI_ALERT       # above the industry 0.25 band


def test_multivariate_correlation_flip_detected_by_domain_classifier():
    # lecture example: marginals unchanged, correlation 0.9 -> -0.9
    rng = np.random.default_rng(0)
    def corr(n, rho):
        z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
        return pd.DataFrame(z, columns=["a", "b"])
    ref, cur = corr(600, 0.9), corr(200, -0.9)
    assert abs(psi(ref["a"], cur["a"])) < PSI_ALERT        # marginal looks fine
    # linear classifier can't see a pure correlation flip; add the product term
    ref["ab"], cur["ab"] = ref.a * ref.b, cur.a * cur.b
    assert domain_classifier_auc(ref, cur) > 0.85


def test_insufficient_window_not_evaluated():
    rep = check_drift(feats(800, 1), feats(MIN_CURRENT - 1, 2))
    assert not rep.evaluated and not rep.actionable
    assert "insufficient_current_window" in rep.reasons


def test_label_shift_and_performance_drift():
    ref = feats(800, 1); cur = feats(60, 2)
    y = np.r_[np.zeros(45), np.ones(5)].astype(int)            # 10% UP vs 53% ref
    matured = pd.DataFrame({"probability_up": np.full(50, 0.53), "y": y})
    rep = check_drift(ref, cur, reference_up_rate=0.53, matured=matured,
                      reference_brier=0.249)
    assert rep.label_shift and rep.performance_drift and rep.actionable


def test_no_label_or_perf_alert_below_min_samples():
    matured = pd.DataFrame({"probability_up": [0.9] * 10, "y": [0] * 10})
    rep = check_drift(feats(800, 1), feats(60, 2), reference_up_rate=0.53,
                      matured=matured, reference_brier=0.249)
    assert not rep.label_shift and not rep.performance_drift


def test_report_is_json_serialisable():
    import json
    rep = check_drift(feats(800, 1), feats(60, 3, ret_scale=0.06))
    d = rep.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["statistic"] is not None and set(d["features"]) == set(DRIFT_FEATURES)
