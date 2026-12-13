#!/usr/bin/env python3
"""Deterministic 8-model 8-way TTA inference & WKT vectorization for final Zindi HOTOSM submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from hotosm_roads.config import VectorizeConfig, resolve_device
from hotosm_roads.dataset import RoadTileDataset, build_val_transforms
from hotosm_roads.infer import load_models_from_checkpoints
from hotosm_roads.model import predict_probs_tta
from hotosm_roads.wkt_utils import mask_to_multilinestring_wkt, validate_submission

CHECKPOINT_MAP = {
    "mitb3_pseudo_f0":    "mit_b3_pseudo_fold0/best_fold0.pt",
    "conv_pseudo_f0":     "convnext_small_pseudo_fold0/best_fold0.pt",
    "convbase_pseudo_f0": "convnext_base_pseudo_fold0/best_fold0.pt",
    "mitb3_pseudo_f1":    "mit_b3_pseudo_fold1/best_fold1.pt",
    "conv_pseudo_f1":     "convnext_small_pseudo_fold1/best_fold1.pt",
    "mitb3_pseudo_f2":    "mit_b3_pseudo_fold2/best_fold2.pt",
    "conv_pseudo_f2":     "convnext_small_pseudo_fold2/best_fold2.pt",
    "conv640_f2":         "convnext_640_fold2/best_fold2.pt",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True, help="Directory containing Test.csv and images/")
    parser.add_argument("--checkpoints-root", type=Path, required=True, help="Root folder containing trained model dirs")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to final_ensemble_manifest.json")
    parser.add_argument("--variant", choices=["slot2", "slot3"], default="slot2")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/tta_cache"))
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    spec = json.loads(args.manifest.read_text())
    blend_weights: list[tuple[str, float]] = spec["blend_weights"]
    cfg_dict = spec["slot2_config"] if args.variant == "slot2" else spec["slot3_config"]
    cfg = VectorizeConfig(**cfg_dict)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(args.test_dir / "Test.csv")
    device = resolve_device()

    for name, _ in blend_weights:
        npz_path = args.cache_dir / f"{name}.npz"
        if npz_path.is_file():
            continue
        ckpt_path = args.checkpoints_root / CHECKPOINT_MAP[name]
        models, image_size = load_models_from_checkpoints([ckpt_path], device=device)
        ds = RoadTileDataset(
            test_df,
            images_dir=args.test_dir / "images",
            transforms=build_val_transforms(image_size),
            is_train=False,
            target_size=image_size,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        prob_maps = {}
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"8x TTA -> {name}"):
                probs = predict_probs_tta(models[0], batch["image"].to(device), use_tta=True)
                for i in range(probs.shape[0]):
                    tid = str(batch["id"][i])
                    oh, ow = int(batch["orig_h"][i]), int(batch["orig_w"][i])
                    p_i = probs[i : i + 1]
                    if p_i.shape[-2:] != (oh, ow):
                        p_i = F.interpolate(p_i, size=(oh, ow), mode="bilinear", align_corners=False)
                    prob_maps[tid] = np.clip(np.round(p_i[0, 0].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        np.savez_compressed(npz_path, **prob_maps)

    handles = [(np.load(args.cache_dir / f"{name}.npz"), float(w)) for name, w in blend_weights]
    rows = []
    for row in tqdm(test_df.itertuples(index=False), total=len(test_df), desc="Vectorizing ensemble"):
        tid = str(row.ID)
        mpp = float(row.metres_per_pixel) if pd.notna(row.metres_per_pixel) else 0.3
        ens_prob = sum(w * (z[tid].astype(np.float32) / 255.0) for z, w in handles)
        wkt = mask_to_multilinestring_wkt(ens_prob, metres_per_pixel=mpp, cfg=cfg)
        rows.append({"ID": tid, "geometry": wkt, "metres_per_pixel": ""})

    sub_df = pd.DataFrame(rows, columns=["ID", "geometry", "metres_per_pixel"])
    errors = validate_submission(sub_df, expected_ids=list(test_df["ID"].astype(str)))
    if errors:
        raise ValueError("Submission validation failed:\n" + "\n".join(errors[:10]))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(args.output_csv, index=False)
    print(f"Saved validated submission -> {args.output_csv}")


if __name__ == "__main__":
    main()
