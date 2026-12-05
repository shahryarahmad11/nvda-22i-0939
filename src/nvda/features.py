"""Leakage-safe features and labels.

Every feature for row t is a function of bars[0..t] only (rolling windows are
trailing, no centering, no backward fill). The label for row t uses close[t+1]
and therefore does not exist for the last row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_5", "ret_10", "ret_20",
    "vol_5", "vol_20",
    "range_rel", "body_rel",
    "volume_ratio_20",
    "dist_sma_20",
]
# Rows needed before every feature is defined (ret_20 needs 21 closes,
# vol_20 needs 20 one-day returns -> 21 closes).
MIN_HISTORY = 21

BASELINE_WINDOW = 60
BASELINE_CLIP = (0.05, 0.95)


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Return a frame indexed like ``bars`` with FEATURE_COLUMNS plus ``date``.

    ``bars`` must be validated and sorted ascending by date.
    """
    close = bars["close"].astype(float)
    log_close = np.log(close)
    r1 = log_close.diff()

    f = pd.DataFrame(index=bars.index)
    f["date"] = bars["date"].values
    for k in (1, 2, 5, 10, 20):
        f[f"ret_{k}"] = log_close.diff(k)
    f["vol_5"] = r1.rolling(5, min_periods=5).std()
    f["vol_20"] = r1.rolling(20, min_periods=20).std()
    f["range_rel"] = (bars["high"] - bars["low"]) / close
    f["body_rel"] = (bars["close"] - bars["open"]) / close

    vol = bars["volume"].astype(float)
    vol_mean = vol.rolling(20, min_periods=20).mean()
    f["volume_ratio_20"] = (vol / vol_mean.replace(0.0, np.nan))
    sma = close.rolling(20, min_periods=20).mean()
    f["dist_sma_20"] = close / sma - 1.0

    # drift-monitoring only (not a model input): volume vs a slow causal baseline,
    # so a persistent volume regime change is not normalised away within 20 days
    vol_med = vol.rolling(120, min_periods=60).median()
    f["volume_ratio_120"] = vol / vol_med.replace(0.0, np.nan)

    cols = FEATURE_COLUMNS + ["volume_ratio_120"]
    f[cols] = f[cols].replace([np.inf, -np.inf], np.nan)
    return f


def make_labels(bars: pd.DataFrame) -> pd.Series:
    """y[t] = 1 if close[t+1] > close[t] else 0 (ties = 0); last row NaN."""
    close = bars["close"].astype(float)
    nxt = close.shift(-1)
    y = (nxt > close).astype(float)
    y[nxt.isna()] = np.nan
    return y.rename("y")


def build_dataset(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Training rows only: features fully defined and label known.

    Returns (X, y, dates). The label cutoff (latest date used, incl. labels)
    is the date *after* the last returned date, i.e. ``bars.date`` of the
    next row; see ``label_cutoff``.
    """
    f = build_features(bars)
    y = make_labels(bars)
    mask = f[FEATURE_COLUMNS].notna().all(axis=1) & y.notna()
    return (f.loc[mask, FEATURE_COLUMNS].reset_index(drop=True),
            y[mask].astype(int).reset_index(drop=True),
            f.loc[mask, "date"].reset_index(drop=True))


def label_cutoff(bars: pd.DataFrame) -> str | None:
    """Latest date of any observation used in fitting on ``bars`` (incl. labels)."""
    y = make_labels(bars)
    labelled = y.notna()
    if not labelled.any():
        return None
    last_idx = labelled[labelled].index[-1]
    return str(bars.loc[last_idx + 1, "date"])


def latest_features(bars: pd.DataFrame) -> pd.DataFrame | None:
    """Feature row for the last bar, or None if any feature is undefined."""
    if len(bars) < MIN_HISTORY:
        return None
    row = build_features(bars).iloc[[-1]][FEATURE_COLUMNS]
    if row.isna().any(axis=1).iloc[0]:
        return None
    return row.reset_index(drop=True)


def baseline_probability(labels: pd.Series | np.ndarray,
                         window: int = BASELINE_WINDOW) -> float | None:
    """Instructor's causal baseline: UP rate over up to the last ``window``
    known labels, clipped to [0.05, 0.95]. None if no labels."""
    arr = pd.Series(labels).dropna().to_numpy()
    if arr.size == 0:
        return None
    p = float(arr[-window:].mean())
    return float(np.clip(p, *BASELINE_CLIP))
