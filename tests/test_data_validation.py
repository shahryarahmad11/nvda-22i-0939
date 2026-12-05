"""Data-quality tests: contract validation, duplicates, hashing, merging."""
from __future__ import annotations

import hashlib
import json
import math

import pandas as pd
import pytest

from nvda.data import (bar_errors, canonical_sha256, df_to_bars, load_dev_csv,
                       merge_history, validate_bars)

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0,
        "close": 123.0, "volume": 210000000}


def bad(**kw):
    return {**GOOD, **kw}


def test_good_bar_is_valid():
    assert bar_errors(GOOD) == []


@pytest.mark.parametrize("bar, err", [
    (bad(close=None), "non_finite_close"),
    (bad(close=float("nan")), "non_finite_close"),
    (bad(open=float("inf")), "non_finite_open"),
    (bad(low=-1.0), "non_positive_low"),
    (bad(volume=-5), "negative_volume"),
    (bad(volume=1.5), "volume_not_integer"),
    (bad(volume=True), "volume_not_integer"),
    (bad(close="123"), "non_finite_close"),
    (bad(high=118.5), "low_gt_high"),
    (bad(open=130.0), "open_outside_range"),
    (bad(close=118.0), "close_outside_range"),
    (bad(date="2025-02-30"), "bad_date"),
    (bad(date="06/03/2025"), "bad_date"),
    ({k: v for k, v in GOOD.items() if k != "volume"}, "missing:volume"),
])
def test_invalid_bars_detected(bar, err):
    assert err in bar_errors(bar)


def test_zero_volume_allowed_and_integral_float_volume_allowed():
    assert bar_errors(bad(volume=0)) == []
    assert bar_errors(bad(volume=210000000.0)) == []


def test_duplicate_dates_reject_all_copies():
    rows = [GOOD, bad(close=122.0), bad(date="2025-03-07")]
    rep = validate_bars(rows)
    assert list(rep.valid["date"]) == ["2025-03-07"]
    assert {r["index"] for r in rep.invalid} == {0, 1}
    assert all("duplicate_date" in r["errors"] for r in rep.invalid)


def test_unsorted_input_flagged_and_sorted():
    rows = [bad(date="2025-03-07"), GOOD]
    rep = validate_bars(rows)
    assert rep.out_of_order and not rep.ok
    assert list(rep.valid["date"]) == ["2025-03-06", "2025-03-07"]


def test_latest_invalid_detected():
    rows = [GOOD, bad(date="2025-03-07", volume=-1)]
    rep = validate_bars(rows)
    assert not rep.latest_is_valid("2025-03-07")
    assert rep.latest_is_valid("2025-03-06")


def test_unit_change_rejected_without_condemning_neighbours():
    rows = [GOOD,
            bad(date="2025-03-07", open=12300.0, high=12500.0, low=12200.0, close=12400.0),  # x100
            bad(date="2025-03-10", close=122.0)]
    rep = validate_bars(rows)
    assert list(rep.valid["date"]) == ["2025-03-06", "2025-03-10"]
    assert "suspected_unit_change_price" in rep.invalid[0]["errors"]


def test_volume_unit_change_rejected_but_real_volume_spike_kept():
    rows = [GOOD, bad(date="2025-03-07", volume=GOOD["volume"] * 1000),
            bad(date="2025-03-10", volume=GOOD["volume"] * 4)]
    rep = validate_bars(rows)
    assert list(rep.valid["date"]) == ["2025-03-06", "2025-03-10"]


def test_canonical_hash_matches_contract_reference():
    rows = [bad(date="2025-03-07"), GOOD]
    ref = json.dumps(sorted(rows, key=lambda b: b["date"]), sort_keys=True,
                     separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert canonical_sha256(rows) == hashlib.sha256(ref.encode()).hexdigest()
    # order of received rows/keys does not change the hash
    assert canonical_sha256(list(reversed(rows))) == canonical_sha256(rows)


def test_canonical_hash_none_when_nan_present():
    assert canonical_sha256([bad(close=math.nan)]) is None


def test_merge_snapshot_is_authoritative_and_keeps_old_history(bars):
    hist = bars.iloc[:50].copy()
    snap = bars.iloc[40:60].copy()
    snap.loc[45, "close"] = snap.loc[45, "close"] * 1.01  # repaired value
    merged = merge_history(hist, snap)
    assert len(merged) == 60
    assert merged["date"].is_unique and merged["date"].is_monotonic_increasing
    assert merged.loc[merged["date"] == bars.loc[45, "date"], "close"].item() == snap.loc[45, "close"]


def test_merge_drops_dates_covered_by_invalid_snapshot_rows(bars):
    hist = bars.iloc[:50].copy()
    snap_valid = bars.iloc[40:50].drop(index=44)
    merged = merge_history(hist, snap_valid, snapshot_dates=bars.loc[40:49, "date"])
    assert bars.loc[44, "date"] not in set(merged["date"])


def test_load_multi_ticker_csv(tmp_path):
    p = tmp_path / "all.csv"
    p.write_text("date,open,high,low,close,volume,Name\n"
                 "2013-02-08,15.07,15.12,14.63,14.75,8407500,AAL\n"
                 "2013-02-08,12.37,12.4699,12.29,12.37,7677336,NVDA\n")
    df = load_dev_csv(p)
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert len(df) == 1 and df["close"].item() == 12.37
    assert validate_bars(df_to_bars(df)).ok


def test_load_rejects_missing_columns(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("date,open,close\n2020-01-01,1,1\n")
    with pytest.raises(ValueError):
        load_dev_csv(p)
