"""Build a domain-clustered StratifiedGroupKFold split for Train.csv.

Groups visually/radiometrically similar tiles (same sensor/lighting/terrain within each
metres_per_pixel stratum) into clusters before splitting across folds so validation
measures cross-domain generalization rather than memorizing local appearance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from hotosm_roads.wkt_utils import EMPTY_WKT


def extract_tile_features(
    df: pd.DataFrame,
    images_dir: Path,
) -> np.ndarray:
    """Compute lightweight radiometric + gradient features for each training tile."""
    feats = np.zeros((len(df), 10), dtype=np.float32)
    for idx, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="Extracting domain features")):
        img_path = images_dir / f"{row.ID}.png"
        with Image.open(img_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        # RGB mean (3), RGB std (3), spatial gradient energy (2), quantile contrast (2)
        mean_rgb = arr.mean(axis=(0, 1))
        std_rgb = arr.std(axis=(0, 1))
        gray = arr.mean(axis=2)
        gx = float(np.abs(np.diff(gray, axis=1)).mean())
        gy = float(np.abs(np.diff(gray, axis=0)).mean())
        q10, q90 = np.quantile(gray, [0.10, 0.90])
        feats[idx, 0:3] = mean_rgb
        feats[idx, 3:6] = std_rgb
        feats[idx, 6] = gx
        feats[idx, 7] = gy
        feats[idx, 8] = float(q10)
        feats[idx, 9] = float(q90)
    return feats


def build_domain_folds(
    train_csv: Path,
    images_dir: Path,
    output_csv: Path,
    n_folds: int = 5,
    clusters_per_large_stratum: int = 20,
    clusters_per_small_stratum: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign domain_cluster and fold columns via StratifiedGroupKFold."""
    df = pd.read_csv(train_csv).copy()
    df["mpp_bucket"] = df["metres_per_pixel"].round(3).astype(str)
    # Merge tiny 0.2477 (n=2) with 0.248 bucket naturally via round(3) -> '0.248'
    df["is_empty"] = (df["geometry"].fillna(EMPTY_WKT).str.strip() == EMPTY_WKT).astype(int)

    feats = extract_tile_features(df, images_dir=images_dir)
    cluster_ids = np.zeros(len(df), dtype=int)
    next_cluster = 0

    for bucket, idxs in df.groupby("mpp_bucket").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=int)
        n_items = len(idx_arr)
        k = clusters_per_large_stratum if n_items >= 500 else min(clusters_per_small_stratum, max(n_folds, n_items // 10))
        k = max(1, min(k, n_items))
        if k == 1:
            cluster_ids[idx_arr] = next_cluster
            next_cluster += 1
            continue
        scaled = StandardScaler().fit_transform(feats[idx_arr])
        labels = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(scaled)
        cluster_ids[idx_arr] = labels + next_cluster
        next_cluster += k

    df["domain_cluster"] = cluster_ids
    strat_target = df["mpp_bucket"] + "_" + df["is_empty"].astype(str)

    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), dtype=int)
    for fold, (_, val_idx) in enumerate(splitter.split(df, y=strat_target, groups=df["domain_cluster"])):
        folds[val_idx] = fold
    df["fold"] = folds

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df[["ID", "metres_per_pixel", "mpp_bucket", "is_empty", "domain_cluster", "fold"]].to_csv(output_csv, index=False)

    print(f"Saved domain folds to {output_csv} ({len(df)} rows, {next_cluster} clusters across {n_folds} folds)")
    print("\nFold distribution by mpp_bucket:")
    print(pd.crosstab(df["fold"], df["mpp_bucket"]))
    print("\nFold empty-tile fraction:")
    print(df.groupby("fold")["is_empty"].mean().round(4))
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Build domain-clustered StratifiedGroupKFold split.")
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--output-csv", type=Path, default=Path("artifacts/train_folds.csv"))
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_domain_folds(
        train_csv=args.train_csv,
        images_dir=args.images_dir,
        output_csv=args.output_csv,
        n_folds=args.n_folds,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
