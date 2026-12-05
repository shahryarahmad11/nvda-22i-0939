"""Date/label leakage tests: features must not see the future."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nvda.features import (FEATURE_COLUMNS, MIN_HISTORY, baseline_probability,
                           build_dataset, build_features, label_cutoff,
                           latest_features, make_labels)


def test_features_are_invariant_to_future_rows(bars):
    """Features at t computed on bars[:t+1] equal those computed on all bars."""
    full = build_features(bars)
    for t in (MIN_HISTORY, 60, len(bars) - 1):
        part = build_features(bars.iloc[: t + 1])
        pd.testing.assert_series_equal(part.iloc[t][FEATURE_COLUMNS],
                                       full.iloc[t][FEATURE_COLUMNS], check_names=False)


def test_perturbing_future_does_not_change_past_features(bars):
    t = 80
    shocked = bars.copy()
    shocked.loc[t + 1:, ["open", "high", "low", "close"]] *= 3.0
    shocked.loc[t + 1:, "volume"] *= 10
    a = build_features(bars).iloc[: t + 1][FEATURE_COLUMNS]
    b = build_features(shocked).iloc[: t + 1][FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(a, b)


def test_label_definition_ties_down_last_row_unknown():
    df = pd.DataFrame({"date": ["d1", "d2", "d3", "d4"],
                       "close": [10.0, 11.0, 11.0, 9.0]})
    y = make_labels(df)
    assert y.iloc[0] == 1 and y.iloc[1] == 0 and y.iloc[2] == 0
    assert np.isnan(y.iloc[3])


def test_dataset_excludes_last_row_and_warmup(bars):
    X, y, dates = build_dataset(bars)
    assert bars["date"].iloc[-1] not in set(dates)
    assert len(X) == len(bars) - (MIN_HISTORY - 1) - 1
    assert not X.isna().any().any()
    assert set(y.unique()) <= {0, 1}


def test_label_cutoff_never_exceeds_as_of(bars):
    for t in (30, 70, len(bars) - 1):
        visible = bars.iloc[: t + 1]
        assert label_cutoff(visible) <= visible["date"].iloc[-1]


def test_latest_features_needs_history(bars):
    assert latest_features(bars.iloc[: MIN_HISTORY - 1]) is None
    row = latest_features(bars)
    assert row is not None and list(row.columns) == FEATURE_COLUMNS


def test_baseline_matches_scoring_rule():
    labels = pd.Series([1] * 100 + [0] * 60)
    assert baseline_probability(labels) == 0.05      # last 60 all DOWN -> clipped
    assert baseline_probability(pd.Series([1, 1, 1])) == 0.95
    assert baseline_probability(pd.Series([1, 0, np.nan, 1, 0])) == 0.5
    assert baseline_probability(pd.Series([], dtype=float)) is None
