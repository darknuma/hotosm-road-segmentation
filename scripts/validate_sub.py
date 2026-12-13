"""Standalone validator for Zindi submission CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hotosm_roads.wkt_utils import EMPTY_WKT, validate_submission


def main() -> None:
    p = argparse.ArgumentParser(description="Validate a Zindi submission CSV against SampleSubmission.")
    p.add_argument("submission_csv", type=Path)
    p.add_argument("--sample-csv", type=Path, default=None)
    args = p.parse_args()

    sub_df = pd.read_csv(args.submission_csv, keep_default_na=False)
    expected_ids = None
    if args.sample_csv is not None:
        sample_df = pd.read_csv(args.sample_csv)
        expected_ids = list(sample_df["ID"].astype(str))

    errors = validate_submission(sub_df, expected_ids=expected_ids)
    if errors:
        print(f"FAILED ({len(errors)} errors):")
        for err in errors[:20]:
            print(f"  - {err}")
        raise SystemExit(1)

    empty_rate = (sub_df["geometry"].str.strip() == EMPTY_WKT).mean()
    print(f"PASSED: {len(sub_df)} rows valid. Empty prediction rate: {empty_rate:.2%}")


if __name__ == "__main__":
    main()
