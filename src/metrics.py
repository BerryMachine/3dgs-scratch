"""Evaluation metrics: PSNR, SSIM, LPIPS.

Standard NeRF-synthetic eval triplet on the test split. LPIPS via the `lpips`
package (AlexNet backbone, the common reported variant).
"""

from __future__ import annotations


def psnr(pred, target):
    raise NotImplementedError("Phase 1")


def ssim(pred, target):
    raise NotImplementedError("Phase 1: 11x11 Gaussian window")


def lpips(pred, target):
    raise NotImplementedError("Phase 2: lpips package, AlexNet backbone")
