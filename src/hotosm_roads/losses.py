"""Road-topology-aware segmentation losses (Weighted BCE + Micro Soft Dice + Soft-clDice)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 4) -> torch.Tensor:
    """Differentiable morphological skeletonization tuned for thin 3-6px road masks."""
    opened = _soft_open(img)
    skel = F.relu(img - opened)
    curr = img
    for _ in range(iters):
        curr = _soft_erode(curr)
        opened = _soft_open(curr)
        delta = F.relu(curr - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class MicroSoftDiceLoss(nn.Module):
    """Micro-averaged Soft Dice across the full batch (matches pooled Buffered F1 and handles empty tiles)."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).float()
        targets = targets.float()
        inter = (probs * targets).sum()
        denom = probs.sum() + targets.sum()
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice


class SoftclDiceLoss(nn.Module):
    """Soft-clDice loss directly optimizing centerline connectivity and topology."""

    def __init__(self, iters: int = 4, smooth: float = 1.0) -> None:
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).float()
        targets = targets.float()
        skel_pred = soft_skeletonize(probs, iters=self.iters)
        skel_true = soft_skeletonize(targets, iters=self.iters)
        tprec = ((skel_pred * targets).sum() + self.smooth) / (skel_pred.sum() + self.smooth)
        tsens = ((skel_true * probs).sum() + self.smooth) / (skel_true.sum() + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)
        return 1.0 - cl_dice


class RoadTopologyLoss(nn.Module):
    """Combined Pos-Weighted BCE + Micro SoftDice + Soft-clDice loss for thin road networks."""

    def __init__(
        self,
        bce_weight: float = 0.35,
        dice_weight: float = 0.45,
        cldice_weight: float = 0.20,
        cldice_iters: int = 4,
        pos_weight: float = 10.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cldice_weight = cldice_weight
        self.pos_weight = pos_weight
        self.dice = MicroSoftDiceLoss()
        self.cldice = SoftclDiceLoss(iters=cldice_iters)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = torch.zeros((), device=logits.device, dtype=torch.float32)
        if self.bce_weight > 0:
            pw = torch.tensor([self.pos_weight], device=logits.device, dtype=torch.float32)
            bce = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), pos_weight=pw)
            loss = loss + self.bce_weight * bce
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * self.dice(logits, targets)
        if self.cldice_weight > 0:
            loss = loss + self.cldice_weight * self.cldice(logits, targets)
        return loss
