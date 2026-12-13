"""Run immediately after downloading the Zindi dataset to inspect schema, scale, and splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from hotosm_roads.wkt_utils import EMPTY_WKT, parse_wkt_lines


def inspect_dataset(data_dir: Path, train_csv: str, test_csv: str, images_subdir: str) -> None:
    train_path = data_dir / train_csv
    test_path = data_dir / test_csv
    img_dir = data_dir / images_subdir

    train_df = pd.read_csv(train_path)
    print(f"=== Train ({train_path}) ===")
    print(f"Shape: {train_df.shape}")
    print(f"Columns: {list(train_df.columns)}")
    print(train_df.head(3))

    if "metres_per_pixel" in train_df.columns:
        print("\nmetres_per_pixel summary (train):")
        print(train_df["metres_per_pixel"].describe())

    if "geometry" in train_df.columns:
        empty_frac = (train_df["geometry"].fillna(EMPTY_WKT).str.strip() == EMPTY_WKT).mean()
        print(f"\nEmpty geometry fraction: {empty_frac:.3f}")
        seg_counts = [len(parse_wkt_lines(g)) for g in train_df["geometry"].head(200)]
        print(f"Sampled LineStrings per tile (first 200): mean={np.mean(seg_counts):.2f}, max={np.max(seg_counts)}")

    for col in train_df.columns:
        if col not in ("ID", "geometry", "metres_per_pixel"):
            print(f"\nColumn '{col}' unique values: {train_df[col].nunique()}")
            print(train_df[col].value_counts().head(10))

    if test_path.exists():
        test_df = pd.read_csv(test_path)
        print(f"\n=== Test ({test_path}) ===")
        print(f"Shape: {test_df.shape}")
        print(f"Columns: {list(test_df.columns)}")
        if "metres_per_pixel" in test_df.columns:
            print("metres_per_pixel summary (test):")
            print(test_df["metres_per_pixel"].describe())

    if img_dir.exists():
        img_files = sorted([p for p in img_dir.iterdir() if p.is_file()])
        print(f"\n=== Images ({img_dir}) ===")
        print(f"File count: {len(img_files)}")
        if img_files:
            sizes = set()
            modes = set()
            for p in img_files[:30]:
                with Image.open(p) as im:
                    sizes.add(im.size)
                    modes.add(im.mode)
            print(f"Sampled extensions: {sorted({p.suffix for p in img_files[:50]})}")
            print(f"Sampled image sizes (W, H): {sorted(sizes)}")
            print(f"Sampled image modes: {sorted(modes)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect downloaded Zindi HOTOSM dataset.")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--train-csv", type=str, default="train.csv")
    p.add_argument("--test-csv", type=str, default="test.csv")
    p.add_argument("--images-subdir", type=str, default="images")
    args = p.parse_args()
    inspect_dataset(args.data_dir, args.train_csv, args.test_csv, args.images_subdir)


if __name__ == "__main__":
    main()
