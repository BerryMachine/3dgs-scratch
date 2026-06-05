"""Black-box: photometric losses. Run after src/training/losses.py changes.

Verifies L1, windowed SSIM (identity, symmetry, ordering, bounds), the
D-SSIM = 1-SSIM convention, the lambda-weighted combination (Kerbl Eq. 7),
and end-to-end gradient flow.
"""

import torch

from src.training.losses import (
    _gaussian_window,
    dssim_loss,
    l1_loss,
    photometric_loss,
    ssim,
)

torch.manual_seed(0)


def rand_img(c=3, h=32, w=32):
    return torch.rand(c, h, w)


def test_l1_zero_on_identity_and_known_value():
    img = rand_img()
    assert l1_loss(img, img).item() == 0.0
    pred = torch.zeros(3, 16, 16)
    target = torch.full((3, 16, 16), 0.5)
    assert torch.isclose(l1_loss(pred, target), torch.tensor(0.5))


def test_ssim_identity_is_one():
    img = rand_img()
    assert torch.isclose(ssim(img, img), torch.tensor(1.0), atol=1e-5)


def test_dssim_and_photometric_zero_on_identity():
    img = rand_img()
    assert torch.isclose(dssim_loss(img, img), torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(photometric_loss(img, img), torch.tensor(0.0), atol=1e-5)


def test_ssim_symmetric():
    a, b = rand_img(), rand_img()
    assert torch.isclose(ssim(a, b), ssim(b, a), atol=1e-6)


def test_ssim_bounded_and_ordered():
    target = rand_img()
    near = (target + 0.02 * torch.randn_like(target)).clamp(0, 1)
    far = (target + 0.40 * torch.randn_like(target)).clamp(0, 1)
    s_near, s_far = ssim(near, target), ssim(far, target)
    assert s_near <= 1.0 + 1e-5
    assert s_near > s_far                      # more similar -> higher SSIM


def test_photometric_matches_lambda_weighting():
    pred, target = rand_img(), rand_img()
    lam = 0.2
    expected = (1 - lam) * l1_loss(pred, target) + lam * (1 - ssim(pred, target))
    assert torch.isclose(photometric_loss(pred, target, lambda_dssim=lam), expected, atol=1e-6)


def test_gaussian_window_normalized():
    w = _gaussian_window(size=11, channels=3)
    assert w.shape == (3, 1, 11, 11)
    # each per-channel kernel integrates to 1 (true weighted mean)
    assert torch.allclose(w[0].sum(), torch.tensor(1.0), atol=1e-6)


def test_gradients_flow_through_loss():
    pred = rand_img().requires_grad_(True)
    target = rand_img()
    photometric_loss(pred, target).backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0
