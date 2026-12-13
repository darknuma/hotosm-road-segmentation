"""Dataset, domain-generalization augmentations, and synthetic tile generator."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import albumentations as A
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from hotosm_roads.wkt_utils import EMPTY_WKT, lines_to_wkt, rasterize_road_target
from shapely.geometry import LineString

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transforms(image_size: int) -> A.Compose:
    """Strong geometric + radiometric augmentations for unseen-region generalization."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.06, p=0.75),
            A.OneOf(
                [
                    A.RandomGamma(gamma_limit=(75, 130), p=1.0),
                    A.CLAHE(clip_limit=3.0, p=1.0),
                    A.ToGray(p=1.0),
                ],
                p=0.30,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.ImageCompression(quality_range=(55, 95), p=1.0),
                    A.GaussNoise(p=1.0),
                ],
                p=0.35,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_val_transforms(image_size: int) -> A.Compose:
    """Deterministic validation/inference preprocessing."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def find_image_path(images_dir: Path, row: pd.Series, image_col: str | None = None) -> Path:
    """Resolve tile image path from row metadata or ID."""
    if image_col and image_col in row and pd.notna(row[image_col]):
        cand = Path(str(row[image_col]))
        if cand.is_file():
            return cand
        cand2 = images_dir / cand
        if cand2.is_file():
            return cand2

    tile_id = str(row["ID"])
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
        cand = images_dir / f"{tile_id}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate image for ID={tile_id} under {images_dir}")


class RoadTileDataset(Dataset):
    """PyTorch Dataset for satellite/aerial road tiles and WKT MULTILINESTRING targets."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: Path,
        transforms: Callable | None = None,
        is_train: bool = True,
        road_half_width_m: float = 1.0,
        default_mpp: float = 0.3,
        image_col: str | None = None,
        target_size: int | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.transforms = transforms
        self.is_train = is_train
        self.road_half_width_m = road_half_width_m
        self.default_mpp = default_mpp
        self.image_col = image_col
        self.target_size = target_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.df.iloc[idx]
        img_path = find_image_path(self.images_dir, row, image_col=self.image_col)
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            orig_w, orig_h = im_rgb.size
            if self.target_size is not None and (orig_w != self.target_size or orig_h != self.target_size):
                im_rgb = im_rgb.resize((self.target_size, self.target_size), Image.Resampling.BILINEAR)
            rgb = np.asarray(im_rgb, dtype=np.uint8)

        mpp = float(row["metres_per_pixel"]) if "metres_per_pixel" in row and pd.notna(row["metres_per_pixel"]) else self.default_mpp

        if self.is_train and "geometry" in row:
            mask_h, mask_w = rgb.shape[:2]
            mask = rasterize_road_target(
                row["geometry"],
                height=mask_h,
                width=mask_w,
                metres_per_pixel=mpp,
                half_width_m=self.road_half_width_m,
                scale_x=mask_w / float(orig_w),
                scale_y=mask_h / float(orig_h),
            )
            if self.transforms is not None:
                aug = self.transforms(image=rgb, mask=mask)
                img_np = aug["image"]
                mask_np = aug["mask"]
            else:
                img_np = rgb.astype(np.float32) / 255.0
                mask_np = mask
            img_t = torch.from_numpy(np.transpose(img_np, (2, 0, 1)).astype(np.float32))
            mask_t = torch.from_numpy(mask_np[None, ...].astype(np.float32))
            return {
                "id": str(row["ID"]),
                "image": img_t,
                "mask": mask_t,
                "orig_h": orig_h,
                "orig_w": orig_w,
                "metres_per_pixel": mpp,
                "geometry": str(row["geometry"]) if pd.notna(row["geometry"]) else EMPTY_WKT,
            }

        if self.transforms is not None:
            aug = self.transforms(image=rgb)
            img_np = aug["image"]
        else:
            img_np = rgb.astype(np.float32) / 255.0
        img_t = torch.from_numpy(np.transpose(img_np, (2, 0, 1)).astype(np.float32))
        return {
            "id": str(row["ID"]),
            "image": img_t,
            "orig_h": orig_h,
            "orig_w": orig_w,
            "metres_per_pixel": mpp,
        }


def generate_synthetic_dataset(
    root_dir: Path,
    num_train: int = 16,
    num_test: int = 6,
    tile_size: int = 256,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate a synthetic satellite-like road dataset for pipeline verification."""
    rng = np.random.default_rng(seed)
    root = Path(root_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def make_sample(idx: int, is_train: bool) -> dict[str, object]:
        tile_id = f"ID_{idx:06d}"
        mpp = float(rng.choice([0.15, 0.30, 0.50]))
        region = f"region_{idx % 4}"

        # Textured vegetation/soil background
        bg = rng.integers(55, 110, size=(tile_size, tile_size, 3), dtype=np.uint8)
        bg[:, :, 1] = np.clip(bg[:, :, 1].astype(np.int16) + 25, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(bg)
        draw = ImageDraw.Draw(pil_img)

        lines: list[LineString] = []
        if idx % 5 != 4:  # Leave 20% empty road tiles to test EMPTY handling
            n_roads = int(rng.integers(1, 4))
            for _ in range(n_roads):
                if rng.random() < 0.5:
                    x0, y0 = 10.0, float(rng.uniform(25, tile_size - 25))
                    x1, y1 = float(tile_size - 10), float(rng.uniform(25, tile_size - 25))
                else:
                    x0, y0 = float(rng.uniform(25, tile_size - 25)), 10.0
                    x1, y1 = float(rng.uniform(25, tile_size - 25)), float(tile_size - 10)
                xm = 0.5 * (x0 + x1) + float(rng.uniform(-20, 20))
                ym = 0.5 * (y0 + y1) + float(rng.uniform(-20, 20))
                pts = [(x0, y0), (xm, ym), (x1, y1)]
                road_w = max(3, int(round(2.4 / mpp)))
                draw.line(pts, fill=(190, 180, 165), width=road_w)
                lines.append(LineString(pts))

        pil_img.save(img_dir / f"{tile_id}.png")
        row: dict[str, object] = {
            "ID": tile_id,
            "metres_per_pixel": mpp,
            "region": region,
        }
        if is_train:
            row["geometry"] = lines_to_wkt(lines) if lines else EMPTY_WKT
        return row

    train_rows = [make_sample(i, is_train=True) for i in range(num_train)]
    test_rows = [make_sample(1000 + i, is_train=False) for i in range(num_test)]

    train_csv = root / "train.csv"
    test_csv = root / "test.csv"
    pd.DataFrame(train_rows).to_csv(train_csv, index=False)
    pd.DataFrame(test_rows).to_csv(test_csv, index=False)
    return train_csv, test_csv
