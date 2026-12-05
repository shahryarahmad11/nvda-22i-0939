"""Extract validated NVDA bars from the development CSV into data/nvda.csv.

Used to create the two DVC-versioned snapshots:
    v1: python scripts/prepare_data.py --src ~/all_stocks_5yr.csv --cutoff 2016-12-30
    v2: python scripts/prepare_data.py --src ~/all_stocks_5yr.csv
Fails loudly if any source row is invalid (no silent repair).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.data import df_to_bars, file_sha256, load_dev_csv, validate_bars  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="development CSV (single or multi-ticker)")
    ap.add_argument("--out", default="data/nvda.csv")
    ap.add_argument("--cutoff", default=None, help="keep rows with date <= cutoff")
    ap.add_argument("--symbol", default="NVDA")
    args = ap.parse_args()

    raw = load_dev_csv(args.src, args.symbol)
    report = validate_bars(df_to_bars(raw))
    if not report.ok:
        print(json.dumps(report.summary(), indent=2), file=sys.stderr)
        return 1
    df = report.valid
    if args.cutoff:
        df = df[df["date"] <= args.cutoff]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(json.dumps({
        "out": str(out), "rows": len(df),
        "first_date": df["date"].iloc[0], "last_date": df["date"].iloc[-1],
        "sha256": file_sha256(out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
