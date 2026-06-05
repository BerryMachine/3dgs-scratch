"""Training losses.

L = (1 - λ) * L1 + λ * L_D-SSIM,  λ = 0.2  (Kerbl et al. 2023, Eq. 7).
D-SSIM = 1 - SSIM, computed with an 11x11 Gaussian window.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F

# L1 — mean absolute error between render and target, both (3,H,W) in [0,1]:
def l1_loss(pred, target):
    return (pred - target).abs().mean()

def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    """Separable Gaussian -> (channels, 1, size, size), normalized to sum 1."""
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = g[:, None] * g[None, :]                          # (size, size)
    return w2d.expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor, size: int = 11) -> torch.Tensor:
    """Windowed SSIM (Wang et al. 2004), per-channel. Returns a scalar in (-1, 1]."""
    if pred.dim() == 3:                                    # (3,H,W) -> (1,3,H,W)
        pred, target = pred.unsqueeze(0), target.unsqueeze(0)
    c = pred.shape[-3]
    w = _gaussian_window(size, channels=c).to(pred)        # match device + dtype
    pad = size // 2

    mu1 = F.conv2d(pred, w, padding=pad, groups=c)
    mu2 = F.conv2d(target, w, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, w, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, w, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, w, padding=pad, groups=c) - mu12

    c1, c2 = 0.01 ** 2, 0.03 ** 2                          # data range = 1.0
    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


def dssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - SSIM (graphdeco convention)."""
    return 1.0 - ssim(pred, target)


def photometric_loss(pred: torch.Tensor, target: torch.Tensor,
                     lambda_dssim: float = 0.2) -> torch.Tensor:
    """(1-λ)·L1 + λ·D-SSIM. λ from configs/training/vanilla.yaml."""
    return (1.0 - lambda_dssim) * l1_loss(pred, target) + lambda_dssim * dssim_loss(pred, target)