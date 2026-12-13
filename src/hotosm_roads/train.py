"""Reproducible training pipeline with region-aware CV and competition metric evaluation."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from hotosm_roads.config import TrainConfig, VectorizeConfig, resolve_device, seed_everything
from hotosm_roads.dataset import RoadTileDataset, build_train_transforms, build_val_transforms
from hotosm_roads.losses import RoadTopologyLoss
from hotosm_roads.metrics import EvaluationResult, evaluate_predictions
from hotosm_roads.model import build_model, predict_probs_tta
from hotosm_roads.wkt_utils import mask_to_multilinestring_wkt


def _trim_memory() -> None:
    """Force Python GC and release retained glibc C-heap arenas (Shapely/GEOS)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def make_folds(df: pd.DataFrame, n_folds: int, seed: int, group_col: str | None = None) -> pd.Series:
    """Create GroupKFold splits when a region/source column is available, else KFold."""
    if group_col is None:
        for cand in ("region", "aoi", "source", "area", "country", "group"):
            if cand in df.columns and df[cand].nunique() >= n_folds:
                group_col = cand
                break

    folds = np.zeros(len(df), dtype=int)
    if group_col and group_col in df.columns and df[group_col].nunique() >= n_folds:
        splitter = GroupKFold(n_splits=n_folds)
        for fold, (_, val_idx) in enumerate(splitter.split(df, groups=df[group_col])):
            folds[val_idx] = fold
        print(f"Using GroupKFold on '{group_col}' ({df[group_col].nunique()} groups)")
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (_, val_idx) in enumerate(splitter.split(df)):
            folds[val_idx] = fold
        print("Warning: no region/group column found; falling back to shuffled KFold.")
    return pd.Series(folds, index=df.index)


@torch.no_grad()
def evaluate_fold(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    vec_cfg: VectorizeConfig,
    use_tta: bool = True,
    return_probs: bool = False,
) -> tuple[EvaluationResult, list[dict[str, object]], dict[str, np.ndarray]]:
    """Run validation inference, vectorize masks, and compute the 50/30/20 score."""
    model.eval()
    gt_wkts: list[str] = []
    pred_wkts: list[str] = []
    shapes: list[tuple[int, int]] = []
    mpps: list[float] = []
    oof_records: list[dict[str, object]] = []
    prob_maps: dict[str, np.ndarray] = {}

    for batch in val_loader:
        images = batch["image"].to(device)
        probs = predict_probs_tta(model, images, use_tta=use_tta)
        for i in range(images.shape[0]):
            tile_id = str(batch["id"][i])
            orig_h = int(batch["orig_h"][i])
            orig_w = int(batch["orig_w"][i])
            mpp = float(batch["metres_per_pixel"][i])
            p_i = probs[i : i + 1]
            if p_i.shape[-2:] != (orig_h, orig_w):
                p_i = F.interpolate(p_i, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            prob_np = p_i[0, 0].cpu().numpy()
            if return_probs:
                prob_maps[tile_id] = np.clip(np.round(prob_np * 255.0), 0, 255).astype(np.uint8)
            pred_wkt = mask_to_multilinestring_wkt(prob_np, metres_per_pixel=mpp, cfg=vec_cfg)
            gt_wkt = str(batch["geometry"][i])
            gt_wkts.append(gt_wkt)
            pred_wkts.append(pred_wkt)
            shapes.append((orig_h, orig_w))
            mpps.append(mpp)
            oof_records.append(
                {
                    "ID": tile_id,
                    "geometry": pred_wkt,
                    "gt_geometry": gt_wkt,
                    "metres_per_pixel": mpp,
                    "height": orig_h,
                    "width": orig_w,
                }
            )

    result = evaluate_predictions(
        gt_wkts=gt_wkts,
        pred_wkts=pred_wkts,
        tile_shapes=shapes,
        metres_per_pixel=mpps,
    )
    del gt_wkts, pred_wkts, shapes, mpps
    _trim_memory()
    return result, oof_records, prob_maps


def _build_domain_sampler(trn_df: pd.DataFrame, max_boost: float = 4.0) -> WeightedRandomSampler:
    """Upweight under-represented metres_per_pixel clusters without destabilizing training."""
    buckets = trn_df["metres_per_pixel"].round(3).astype(str)
    counts = buckets.value_counts()
    max_count = float(counts.max())
    raw_weights = buckets.map(lambda b: min(max_boost, math.sqrt(max_count / float(counts[b]))))
    weights = torch.tensor(raw_weights.to_numpy(dtype=np.float64), dtype=torch.double)
    return WeightedRandomSampler(weights=weights, num_samples=len(trn_df), replacement=True)


def train_one_fold(
    cfg: TrainConfig,
    vec_cfg: VectorizeConfig | None = None,
    group_col: str | None = None,
    folds_csv: Path | None = None,
    domain_balance: bool = True,
    save_oof_probs: bool = True,
    eval_every: int = 1,
    device_str: str | None = None,
) -> dict[str, object]:
    """Train a single fold and save best checkpoint + OOF predictions."""
    seed_everything(cfg.seed)
    vec_cfg = vec_cfg or VectorizeConfig()
    device = resolve_device(device_str)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(Path(cfg.data_dir) / cfg.train_csv)
    if folds_csv is not None:
        folds_df = pd.read_csv(folds_csv)[["ID", "fold"]]
        train_df = train_df.drop(columns=["fold"], errors="ignore").merge(folds_df, on="ID", how="inner")
        print(f"Loaded precomputed folds from {folds_csv} ({len(train_df)} rows)")
    elif "fold" not in train_df.columns:
        train_df["fold"] = make_folds(train_df, n_folds=cfg.n_folds, seed=cfg.seed, group_col=group_col)

    # Pseudo-labeled tiles carry fold = -1, so they enter trn_df while val_df stays 100% real & leak-free.
    trn_df = train_df[train_df["fold"] != cfg.fold].reset_index(drop=True)
    val_df = train_df[train_df["fold"] == cfg.fold].reset_index(drop=True)

    images_dir = Path(cfg.data_dir) / cfg.images_subdir
    trn_ds = RoadTileDataset(
        trn_df,
        images_dir=images_dir,
        transforms=build_train_transforms(cfg.image_size),
        is_train=True,
        road_half_width_m=cfg.road_half_width_m,
        target_size=cfg.image_size,
    )
    val_ds = RoadTileDataset(
        val_df,
        images_dir=images_dir,
        transforms=build_val_transforms(cfg.image_size),
        is_train=True,
        road_half_width_m=cfg.road_half_width_m,
        target_size=cfg.image_size,
    )

    pin_mem = device.type == "cuda"
    sampler = (
        _build_domain_sampler(trn_df)
        if (domain_balance and "metres_per_pixel" in trn_df.columns and trn_df["metres_per_pixel"].round(3).nunique() > 1)
        else None
    )
    trn_loader = DataLoader(
        trn_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
        drop_last=len(trn_ds) >= cfg.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )

    model = build_model(
        arch=cfg.arch,
        encoder_name=cfg.encoder_name,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        use_fallback_unet=cfg.use_fallback_unet,
    ).to(device)

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(model)

    criterion = RoadTopologyLoss(
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        cldice_weight=cfg.cldice_weight,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs), eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_metrics: dict[str, float] = {}
    ckpt_path = out_dir / f"best_fold{cfg.fold}.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in tqdm(trn_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, n_batches)

        if epoch % eval_every == 0 or epoch == cfg.epochs:
            res, oof_records, prob_maps = evaluate_fold(
                model,
                val_loader,
                device=device,
                vec_cfg=vec_cfg,
                use_tta=cfg.use_tta,
                return_probs=save_oof_probs,
            )
            print(
                f"[Fold {cfg.fold} | Epoch {epoch}] loss={avg_loss:.4f} | "
                f"score={res.score:.4f} (F1={res.buffered_f1:.4f}, "
                f"APLS={res.apls:.4f}, TOPO={res.topo_f1:.4f})",
                flush=True,
            )
            if res.score >= best_score:
                best_score = res.score
                best_metrics = {
                    "score": res.score,
                    "buffered_f1": res.buffered_f1,
                    "precision": res.precision,
                    "recall": res.recall,
                    "apls": res.apls,
                    "topo_f1": res.topo_f1,
                    "epoch": epoch,
                }
                raw_model = model.module if isinstance(model, torch.nn.DataParallel) else model
                torch.save(
                    {
                        "model_state": raw_model.state_dict(),
                        "arch": cfg.arch,
                        "encoder_name": cfg.encoder_name,
                        "in_channels": cfg.in_channels,
                        "image_size": cfg.image_size,
                        "use_fallback_unet": cfg.use_fallback_unet,
                        "metrics": best_metrics,
                    },
                    ckpt_path,
                )
                pd.DataFrame(oof_records).to_csv(out_dir / f"oof_fold{cfg.fold}.csv", index=False)
                if save_oof_probs and prob_maps:
                    np.savez_compressed(out_dir / f"oof_probs_fold{cfg.fold}.npz", **prob_maps)

            del oof_records, prob_maps
            _trim_memory()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary_path = out_dir / f"metrics_fold{cfg.fold}.json"
    summary_path.write_text(json.dumps(best_metrics, indent=2))
    return {"checkpoint": str(ckpt_path), "metrics": best_metrics}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HOTOSM road segmentation model.")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--train-csv", type=str, default="train.csv")
    p.add_argument("--images-subdir", type=str, default="images")
    p.add_argument("--arch", type=str, default="unet")
    p.add_argument("--encoder", type=str, default="resnet34")
    p.add_argument("--encoder-weights", type=str, default="imagenet")
    p.add_argument("--fallback-unet", action="store_true")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--group-col", type=str, default=None)
    p.add_argument("--folds-csv", type=Path, default=None)
    p.add_argument("--no-domain-balance", action="store_true")
    p.add_argument("--no-save-oof-probs", action="store_true")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        train_csv=args.train_csv,
        images_subdir=args.images_subdir,
        arch=args.arch,
        encoder_name=args.encoder,
        encoder_weights=None if args.encoder_weights.lower() == "none" else args.encoder_weights,
        use_fallback_unet=args.fallback_unet,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        n_folds=args.n_folds,
        fold=args.fold,
        num_workers=args.num_workers,
        seed=args.seed,
        use_tta=not args.no_tta,
    )
    train_one_fold(
        cfg,
        group_col=args.group_col,
        folds_csv=args.folds_csv,
        domain_balance=not args.no_domain_balance,
        save_oof_probs=not args.no_save_oof_probs,
        eval_every=args.eval_every,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()