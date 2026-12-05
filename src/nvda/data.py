"""Ingestion, validation, canonical hashing and snapshot merging for daily bars.

Policy: invalid observations are rejected, never repaired or imputed.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]

# Suspected unit change (lecture: "unit change x1000" is a data-quality issue,
# not drift). NVDA 2013-2018 extremes: close ratio 0.91..1.30, volume ratio
# 0.24..4.2 day-over-day, so these factors only catch scale errors.
UNIT_JUMP_CLOSE = 3.0
UNIT_JUMP_VOLUME = 50.0


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
def load_dev_csv(path: str | Path, symbol: str = "NVDA") -> pd.DataFrame:
    """Load the development CSV and return the required columns only.

    Accepts the single-ticker format (date,open,high,low,close,volume) and the
    multi-ticker ``all_stocks_5yr`` format with an extra ``Name`` column, in
    which case only ``symbol`` rows are kept. Values are NOT validated here.
    """
    df = pd.read_csv(path, dtype={"date": str})
    df.columns = [c.strip().lower() for c in df.columns]
    if "name" in df.columns:
        df = df[df["name"].astype(str).str.upper() == symbol.upper()]
        df = df.drop(columns=["name"])
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    return df[REQUIRED_COLUMNS].reset_index(drop=True)


def df_to_bars(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a frame to the API bar shape (plain Python scalars)."""
    out = []
    for rec in df[REQUIRED_COLUMNS].to_dict(orient="records"):
        bar = {}
        for k, v in rec.items():
            if k == "date":
                bar[k] = str(v)
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                bar[k] = None
            elif k == "volume" and float(v).is_integer():
                bar[k] = int(v)
            else:
                bar[k] = float(v)
        out.append(bar)
    return out


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _valid_iso_date(v: Any) -> bool:
    if not isinstance(v, str) or len(v) != 10:
        return False
    try:
        return dt.date.fromisoformat(v).isoformat() == v
    except ValueError:
        return False


def bar_errors(bar: Any) -> list[str]:
    """Return the list of contract violations for one bar (empty = valid)."""
    if not isinstance(bar, dict):
        return ["not_an_object"]
    errs: list[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in bar]
    if missing:
        errs.append("missing:" + ",".join(missing))
    if "date" in bar and not _valid_iso_date(bar["date"]):
        errs.append("bad_date")
    for c in PRICE_COLUMNS:
        if c in bar:
            if not _is_number(bar[c]):
                errs.append(f"non_finite_{c}")
            elif bar[c] <= 0:
                errs.append(f"non_positive_{c}")
    if "volume" in bar:
        v = bar["volume"]
        if not _is_number(v) or not float(v).is_integer():
            errs.append("volume_not_integer")
        elif v < 0:
            errs.append("negative_volume")
    if not any(e.startswith(("non_finite", "non_positive", "missing")) for e in errs):
        o, h, lo, c = (bar[k] for k in PRICE_COLUMNS)
        if lo > h:
            errs.append("low_gt_high")
        if not (lo <= o <= h):
            errs.append("open_outside_range")
        if not (lo <= c <= h):
            errs.append("close_outside_range")
    return errs


@dataclass
class ValidationReport:
    valid: pd.DataFrame                      # valid bars, sorted ascending by date
    invalid: list[dict[str, Any]] = field(default_factory=list)  # {index, date, errors}
    out_of_order: bool = False
    n_input: int = 0

    @property
    def n_invalid(self) -> int:
        return len(self.invalid)

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.out_of_order

    def latest_is_valid(self, as_of: str | None) -> bool:
        """True if the bar for ``as_of`` survived validation."""
        if as_of is None or self.valid.empty:
            return False
        return self.valid["date"].iloc[-1] == as_of

    def summary(self) -> dict[str, Any]:
        return {
            "n_input": self.n_input,
            "n_valid": int(len(self.valid)),
            "n_invalid": self.n_invalid,
            "out_of_order": self.out_of_order,
            "invalid": self.invalid[:20],
        }


def validate_bars(bars: Iterable[Any]) -> ValidationReport:
    """Validate a list of bars.

    * Each bar is checked against the field contract.
    * Every row sharing a duplicated date is rejected (we cannot tell which
      one is authoritative, and we never pick one arbitrarily).
    * Non-ascending input is flagged; valid rows are returned sorted.
    """
    bars = list(bars)
    errors = [bar_errors(b) for b in bars]

    dates = [b.get("date") if isinstance(b, dict) else None for b in bars]
    counts: dict[Any, int] = {}
    for d in dates:
        counts[d] = counts.get(d, 0) + 1
    for i, d in enumerate(dates):
        if d is not None and counts[d] > 1:
            errors[i].append("duplicate_date")

    good_dates = [d for d, e in zip(dates, errors) if isinstance(d, str) and _valid_iso_date(d)]
    out_of_order = any(a >= b for a, b in zip(good_dates, good_dates[1:]))

    # Unit-change screen over otherwise-valid rows in date order: compare each
    # bar to the last *accepted* bar so one corrupted bar does not also
    # condemn its neighbour.
    order = sorted((i for i, e in enumerate(errors) if not e), key=lambda i: bars[i]["date"])
    prev = None
    for i in order:
        b = bars[i]
        if prev is not None:
            rc = b["close"] / prev["close"]
            if rc > UNIT_JUMP_CLOSE or rc < 1 / UNIT_JUMP_CLOSE:
                errors[i].append("suspected_unit_change_price")
            if prev["volume"] > 0 and b["volume"] > 0:
                rv = b["volume"] / prev["volume"]
                if rv > UNIT_JUMP_VOLUME or rv < 1 / UNIT_JUMP_VOLUME:
                    errors[i].append("suspected_unit_change_volume")
        if not errors[i]:
            prev = b

    invalid = [
        {"index": i, "date": dates[i], "errors": e}
        for i, e in enumerate(errors)
        if e
    ]
    valid_rows = [b for b, e in zip(bars, errors) if not e]
    valid = pd.DataFrame(valid_rows, columns=REQUIRED_COLUMNS)
    if not valid.empty:
        valid = valid.sort_values("date", kind="stable").reset_index(drop=True)
        valid[PRICE_COLUMNS] = valid[PRICE_COLUMNS].astype(float)
        valid["volume"] = valid["volume"].astype("int64")
    return ValidationReport(valid=valid, invalid=invalid, out_of_order=out_of_order,
                            n_input=len(bars))


# --------------------------------------------------------------------------- #
# Canonical hashing (contract reference implementation)
# --------------------------------------------------------------------------- #
def canonical_json(bars: list[Any]) -> str:
    """Canonical serialization of the *received* bars.

    Sorted by date (stable for duplicates), keys sorted recursively, compact,
    UTF-8, NaN forbidden. Raises ValueError if the bars cannot be serialized.
    """
    def key(b: Any) -> str:
        d = b.get("date") if isinstance(b, dict) else None
        return d if isinstance(d, str) else ""

    ordered = sorted(bars, key=key)
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def canonical_sha256(bars: list[Any]) -> str | None:
    """Lowercase SHA-256 of the canonical snapshot, or None if unserializable."""
    try:
        payload = canonical_json(bars)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# History maintenance
# --------------------------------------------------------------------------- #
def merge_history(history: pd.DataFrame, snapshot_valid: pd.DataFrame,
                  snapshot_dates: Iterable[str] | None = None) -> pd.DataFrame:
    """Merge a validated snapshot into stored valid history.

    The latest snapshot is authoritative for every date it covers:
    stored rows for those dates are dropped (including dates whose snapshot
    row was invalid, so a now-malformed bar is not silently kept), then the
    snapshot's valid rows are added. Older history outside the snapshot's
    window is preserved.
    """
    covered = set(snapshot_dates) if snapshot_dates is not None else set(snapshot_valid["date"])
    keep = history[~history["date"].isin(covered)] if not history.empty else history
    merged = pd.concat([keep, snapshot_valid], ignore_index=True)
    merged = merged.drop_duplicates("date", keep="last")
    return merged.sort_values("date", kind="stable").reset_index(drop=True)
