"""Test inference, multi-fold ensembling, WKT vectorization, and submission validation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from hotosm_roads.config import VectorizeConfig, resolve_device
from hotosm_roads.dataset import RoadTileDataset, build_val_transforms
from hotosm_roads.model import build_model, predict_probs_tta
from hotosm_roads.wkt_utils import mask_to_multilinestring_wkt, validate_submission


def load_models_from_checkpoints(
    checkpoint_paths: Sequence[Path],
    device: torch.device,
) -> tuple[list[torch.nn.Module], int]:
    """Load one or more trained fold checkpoints for ensembled inference."""
    models: list[torch.nn.Module] = []
    image_size = 512
    for ckpt_path in checkpoint_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        image_size = int(ckpt.get("image_size", 512))
        model = build_model(
            arch=str(ckpt.get("arch", "unet")),
            encoder_name=str(ckpt.get("encoder_name", "resnet34")),
            encoder_weights=None,
            in_channels=int(ckpt.get("in_channels", 3)),
            use_fallback_unet=bool(ckpt.get("use_fallback_unet", False)),
        )
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()
        models.append(model)
    return models, image_size


@torch.no_grad()
def predict_submission(
    data_dir: Path,
    checkpoint_paths: Sequence[Path],
    output_csv: Path,
    test_csv: str = "test.csv",
    images_subdir: str = "images",
    batch_size: int = 8,
    num_workers: int = 2,
    use_tta: bool = True,
    vec_cfg: VectorizeConfig | None = None,
    device_str: str | None = None,
) -> Path:
    """Generate and validate a Zindi-compliant submission CSV."""
    vec_cfg = vec_cfg or VectorizeConfig()
    device = resolve_device(device_str)
    models, image_size = load_models_from_checkpoints(checkpoint_paths, device=device)

    test_df = pd.read_csv(Path(data_dir) / test_csv)
    ds = RoadTileDataset(
        test_df,
        images_dir=Path(data_dir) / images_subdir,
        transforms=build_val_transforms(image_size),
        is_train=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    rows: list[dict[str, object]] = []
    for batch in tqdm(loader, desc="Inference"):
        images = batch["image"].to(device)
        ensemble_probs = None
        for model in models:
            p = predict_probs_tta(model, images, use_tta=use_tta)
            ensemble_probs = p if ensemble_probs is None else (ensemble_probs + p)
        ensemble_probs = ensemble_probs / float(len(models))

        for i in range(images.shape[0]):
            orig_h = int(batch["orig_h"][i])
            orig_w = int(batch["orig_w"][i])
            mpp = float(batch["metres_per_pixel"][i])
            p_i = ensemble_probs[i : i + 1]
            if p_i.shape[-2:] != (orig_h, orig_w):
                p_i = F.interpolate(p_i, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            prob_np = p_i[0, 0].cpu().numpy()
            wkt_str = mask_to_multilinestring_wkt(prob_np, metres_per_pixel=mpp, cfg=vec_cfg)
            rows.append(
                {
                    "ID": str(batch["id"][i]),
                    "geometry": wkt_str,
                    "metres_per_pixel": "",
                }
            )

    sub_df = pd.DataFrame(rows, columns=["ID", "geometry", "metres_per_pixel"])
    errors = validate_submission(sub_df, expected_ids=list(test_df["ID"].astype(str)))
    if errors:
        raise ValueError("Submission validation failed:\n" + "\n".join(errors[:10]))

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(output_csv, index=False)
    print(f"Saved valid submission to {output_csv} ({len(sub_df)} rows).")
    return output_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference and create Zindi submission CSV.")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--output-csv", type=Path, default=Path("outputs/submission.csv"))
    p.add_argument("--test-csv", type=str, default="test.csv")
    p.add_argument("--images-subdir", type=str, default="images")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--prob-threshold", type=float, default=0.40)
    p.add_argument("--hysteresis-low", type=float, default=0.25)
    p.add_argument("--min-total-length-m", type=float, default=3.0)
    p.add_argument("--bridge-gap-m", type=float, default=3.0)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    vec_cfg = VectorizeConfig(
        prob_threshold=args.prob_threshold,
        hysteresis_low=args.hysteresis_low,
        min_total_length_m=args.min_total_length_m,
        bridge_gap_m=args.bridge_gap_m,
    )
    predict_submission(
        data_dir=args.data_dir,
        checkpoint_paths=args.checkpoints,
        output_csv=args.output_csv,
        test_csv=args.test_csv,
        images_subdir=args.images_subdir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_tta=not args.no_tta,
        vec_cfg=vec_cfg,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
