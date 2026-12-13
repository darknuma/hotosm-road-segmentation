"""Sweep vectorization & empty-tile thresholds on saved OOF probability maps."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from hotosm_roads.config import VectorizeConfig
from hotosm_roads.metrics import evaluate_predictions
from hotosm_roads.wkt_utils import mask_to_multilinestring_wkt


def tune_thresholds(
    oof_csv: Path,
    oof_probs_npz: Path,
    prob_thresholds: list[float],
    hysteresis_lows: list[float],
    min_lengths_m: list[float],
    bridge_gaps_m: list[float],
) -> tuple[VectorizeConfig, float]:
    df = pd.read_csv(oof_csv)
    npz = np.load(oof_probs_npz)
    tile_ids = list(df["ID"].astype(str))
    gt_wkts = list(df["gt_geometry"])
    mpps = list(df["metres_per_pixel"].astype(float))
    shapes = list(zip(df["height"].astype(int), df["width"].astype(int)))
    probs = [npz[tid].astype(np.float32) / 255.0 for tid in tile_ids]

    best_score = -1.0
    best_cfg = VectorizeConfig()

    combos = list(itertools.product(prob_thresholds, hysteresis_lows, min_lengths_m, bridge_gaps_m))
    print(f"Evaluating {len(combos)} post-processing configurations across {len(df)} OOF tiles...")
    for p_hi, p_lo, min_len, gap_m in combos:
        if p_lo > p_hi:
            continue
        cfg = VectorizeConfig(
            prob_threshold=p_hi,
            hysteresis_low=p_lo,
            min_total_length_m=min_len,
            bridge_gap_m=gap_m,
        )
        pred_wkts = [
            mask_to_multilinestring_wkt(prob_np, metres_per_pixel=mpp, cfg=cfg)
            for prob_np, mpp in zip(probs, mpps)
        ]
        res = evaluate_predictions(
            gt_wkts=gt_wkts,
            pred_wkts=pred_wkts,
            tile_shapes=shapes,
            metres_per_pixel=mpps,
        )
        print(
            f"p_hi={p_hi:.2f} p_lo={p_lo:.2f} min_len={min_len:.1f}m gap={gap_m:.1f}m "
            f"=> score={res.score:.4f} (F1={res.buffered_f1:.4f}, APLS={res.apls:.4f}, TOPO={res.topo_f1:.4f})"
        )
        if res.score > best_score:
            best_score = res.score
            best_cfg = cfg

    print(f"\nBest score={best_score:.4f} with {best_cfg}")
    return best_cfg, best_score


def main() -> None:
    p = argparse.ArgumentParser(description="Tune vectorization thresholds on OOF probability maps.")
    p.add_argument("--oof-csv", type=Path, required=True)
    p.add_argument("--oof-probs-npz", type=Path, required=True)
    p.add_argument("--prob-thresholds", type=float, nargs="+", default=[0.35, 0.40, 0.45, 0.50])
    p.add_argument("--hysteresis-lows", type=float, nargs="+", default=[0.20, 0.25, 0.30])
    p.add_argument("--min-lengths-m", type=float, nargs="+", default=[0.0, 3.0, 6.0])
    p.add_argument("--bridge-gaps-m", type=float, nargs="+", default=[0.0, 2.5, 4.0])
    args = p.parse_args()
    tune_thresholds(
        oof_csv=args.oof_csv,
        oof_probs_npz=args.oof_probs_npz,
        prob_thresholds=args.prob_thresholds,
        hysteresis_lows=args.hysteresis_lows,
        min_lengths_m=args.min_lengths_m,
        bridge_gaps_m=args.bridge_gaps_m,
    )


if __name__ == "__main__":
    main()
