"""Segmentation model builders and D4 test-time augmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyUNet(nn.Module):
    """Lightweight offline-safe UNet used for fast smoke tests and debugging."""

    def __init__(self, in_channels: int = 3, base_ch: int = 24) -> None:
        super().__init__()
        self.enc1 = _DoubleConv(in_channels, base_ch)
        self.enc2 = _DoubleConv(base_ch, base_ch * 2)
        self.enc3 = _DoubleConv(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


def build_model(
    arch: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    use_fallback_unet: bool = False,
) -> nn.Module:
    """Build an open-source segmentation model via segmentation_models_pytorch."""
    if use_fallback_unet:
        return TinyUNet(in_channels=in_channels)

    import segmentation_models_pytorch as smp

    arch_key = arch.lower()
    builders = {
        "unet": smp.Unet,
        "unetplusplus": smp.UnetPlusPlus,
        "fpn": smp.FPN,
        "manet": smp.MAnet,
        "pspnet": smp.PSPNet,
    }
    if arch_key not in builders:
        raise ValueError(f"Unsupported arch={arch!r}. Choose from {sorted(builders)}")

    return builders[arch_key](
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=1,
    )


@torch.no_grad()
def predict_probs_tta(model: nn.Module, images: torch.Tensor, use_tta: bool = True) -> torch.Tensor:
    """Predict road probability maps with optional 8x dihedral (D4) TTA."""
    if not use_tta:
        return torch.sigmoid(model(images))

    probs_sum = torch.zeros(
        (images.shape[0], 1, images.shape[2], images.shape[3]),
        device=images.device,
        dtype=torch.float32,
    )
    count = 0
    for k in range(4):
        rot_img = torch.rot90(images, k=k, dims=(2, 3))
        p_rot = torch.sigmoid(model(rot_img))
        probs_sum += torch.rot90(p_rot, k=(4 - k) % 4, dims=(2, 3))
        count += 1

        flip_img = torch.flip(rot_img, dims=(3,))
        p_flip = torch.sigmoid(model(flip_img))
        p_unflip = torch.flip(p_flip, dims=(3,))
        probs_sum += torch.rot90(p_unflip, k=(4 - k) % 4, dims=(2, 3))
        count += 1

    return probs_sum / float(count)
