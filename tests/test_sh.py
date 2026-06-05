"""Black-box: SH -> RGB evaluation. Run after src/rasterizer/sh.py changes.

Verifies the real SH basis (Kerbl et al. 2023 §4; Plenoxels sh_utils):
  - shape/finiteness,
  - degree-0 is view-independent and round-trips the init color,
  - analytic basis values at canonical directions (+x/+y/+z),
  - progressive-degree warmup ignores higher-order coefficients.
"""

import math

import torch

from src.rasterizer.sh import C0, C1, C2, eval_sh

DEVICE = torch.device("cpu")


def zeros_coeffs(n: int) -> torch.Tensor:
    """(n, 16, 3) of zeros — degree-3 layout (DC + 15 rest)."""
    return torch.zeros(n, 16, 3, device=DEVICE)


def test_output_shape_and_finite():
    n = 5
    coeffs = torch.randn(n, 16, 3, device=DEVICE)
    dirs = torch.nn.functional.normalize(torch.randn(n, 3, device=DEVICE), dim=-1)
    out = eval_sh(3, coeffs, dirs)
    assert out.shape == (n, 3)
    assert out.dtype == coeffs.dtype
    assert torch.isfinite(out).all()


def test_degree0_is_view_independent():
    """At degree 0 only the DC term contributes, so direction is irrelevant."""
    n = 4
    coeffs = zeros_coeffs(n)
    coeffs[:, 0, :] = torch.randn(n, 3)
    dirs_a = torch.nn.functional.normalize(torch.randn(n, 3), dim=-1)
    dirs_b = torch.nn.functional.normalize(torch.randn(n, 3), dim=-1)
    out_a = eval_sh(0, coeffs, dirs_a)
    out_b = eval_sh(0, coeffs, dirs_b)
    assert torch.allclose(out_a, out_b)
    assert torch.allclose(out_a, C0 * coeffs[:, 0, :])


def test_dc_roundtrip_recovers_init_color():
    """sh_dc = (color-0.5)/C0  ==>  clamp_min(eval_sh(0)+0.5, 0) == color.
    This is the exact inverse of GaussianModel's RGB->SH init; if it fails,
    init and eval disagree."""
    n = 6
    color = torch.rand(n, 1, 3) * 0.6 + 0.2          # in [0.2, 0.8], stays >0 after offset
    coeffs = zeros_coeffs(n)
    coeffs[:, 0, :] = ((color - 0.5) / C0).squeeze(1)
    dirs = torch.nn.functional.normalize(torch.randn(n, 3), dim=-1)
    rgb = torch.clamp_min(eval_sh(0, coeffs, dirs) + 0.5, 0.0)
    assert torch.allclose(rgb, color.squeeze(1), atol=1e-6)


def test_degree1_analytic_values():
    """Each degree-1 term isolated at the matching axis gives a known value:
        coeff[1] (-C1*y) at +y -> -C1
        coeff[2] (+C1*z) at +z -> +C1
        coeff[3] (-C1*x) at +x -> -C1
    DC left at zero so only the degree-1 term remains."""
    axes = {
        1: (torch.tensor([[0.0, 1.0, 0.0]]), -C1),  # +y
        2: (torch.tensor([[0.0, 0.0, 1.0]]), +C1),  # +z
        3: (torch.tensor([[1.0, 0.0, 0.0]]), -C1),  # +x
    }
    for idx, (direction, expected) in axes.items():
        coeffs = zeros_coeffs(1)
        coeffs[0, idx, :] = 1.0
        out = eval_sh(1, coeffs, direction)
        assert torch.allclose(out, torch.full((1, 3), expected), atol=1e-6), f"coeff {idx}"


def test_degree2_analytic_value_on_z_axis():
    """coeff[6] term is C2[2]*(2zz - xx - yy); at +z that is 2*C2[2]."""
    coeffs = zeros_coeffs(1)
    coeffs[0, 6, :] = 1.0
    out = eval_sh(2, coeffs, torch.tensor([[0.0, 0.0, 1.0]]))
    assert torch.allclose(out, torch.full((1, 3), 2.0 * C2[2]), atol=1e-6)


def test_warmup_ignores_higher_degree_coeffs():
    """Progressive schedule: evaluating at degree d must not read coeffs of
    degree > d. Plant a huge degree-2 coefficient; degrees 0 and 1 must equal
    the DC-only result, degree 2 must change."""
    coeffs = zeros_coeffs(1)
    coeffs[0, 0, :] = 0.3                  # DC
    coeffs[0, 4, :] = 1000.0              # a degree-2 coeff (index 4)
    direction = torch.nn.functional.normalize(torch.tensor([[0.5, 0.5, 0.5]]), dim=-1)

    dc_only = C0 * coeffs[:, 0, :]
    assert torch.allclose(eval_sh(0, coeffs, direction), dc_only)
    assert torch.allclose(eval_sh(1, coeffs, direction), dc_only)  # degree-1 coeffs are 0
    assert not torch.allclose(eval_sh(2, coeffs, direction), dc_only)


def test_view_dependence_with_degree1():
    """A nonzero degree-1 coeff makes opposite directions differ; the
    difference is symmetric about the DC value (odd-parity basis)."""
    coeffs = zeros_coeffs(1)
    coeffs[0, 0, :] = 0.4                  # DC
    coeffs[0, 2, :] = 0.7                  # +C1*z term
    d_pos = torch.tensor([[0.0, 0.0, 1.0]])
    d_neg = torch.tensor([[0.0, 0.0, -1.0]])
    out_pos = eval_sh(1, coeffs, d_pos)
    out_neg = eval_sh(1, coeffs, d_neg)
    assert not torch.allclose(out_pos, out_neg)
    dc = C0 * coeffs[:, 0, :]
    assert torch.allclose(out_pos - dc, -(out_neg - dc), atol=1e-6)
