"""Black-box: forward rasterization (alpha blend). Run after src/rasterizer/render.py.

Identity-pose camera so on-axis Gaussians land at image center. Most tests use a
BLACK background + WHITE Gaussian, so the rendered value is exactly the accumulated
alpha — making the 2D Gaussian profile, opacity scaling, and occlusion directly
observable. Verifies background fill, peak+falloff, opacity scaling, depth-ordered
occlusion, and gradient flow.
"""

import math

import torch

from src.cameras import Camera
from src.gaussians import GaussianModel
from src.rasterizer.render import render
from src.rasterizer.sh import C0

DEVICE = torch.device("cpu")
H = W = 64
FOV = math.pi / 2                      # focal = 0.5*W/tan(45) = W/2 = 32; cx = cy = 32
BLACK = torch.zeros(3)
WHITE = torch.ones(3)


def make_camera() -> Camera:
    return Camera(c2w=torch.eye(4), width=W, height=H, camera_angle_x=FOV, device=DEVICE)


def make_model(means, scales, colors, opacities) -> GaussianModel:
    """Isotropic Gaussians with per-point scale/color/opacity. active_sh_degree
    stays 0, so colors come straight from sh_dc via the RGB<->SH round-trip."""
    n = means.shape[0]
    m = GaussianModel(sh_degree=3)
    m.means = torch.nn.Parameter(means.clone())
    m.log_scales = torch.nn.Parameter(torch.log(scales).unsqueeze(-1).expand(n, 3).contiguous())
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    m.quats = torch.nn.Parameter(quats)
    m.logit_opacity = torch.nn.Parameter(torch.log(opacities / (1 - opacities)).unsqueeze(-1))
    m.sh_dc = torch.nn.Parameter(((colors - 0.5) / C0).unsqueeze(1))      # (n,1,3)
    m.sh_rest = torch.nn.Parameter(torch.zeros(n, 15, 3))
    return m


def test_empty_scene_returns_background():
    """All Gaussians culled (placed behind the camera) -> pure background."""
    cam = make_camera()
    model = make_model(torch.tensor([[0.0, 0.0, 2.0]]),      # world +z = behind camera
                       torch.tensor([0.5]), WHITE.unsqueeze(0), torch.tensor([0.99]))
    img = render(model, cam, H, W, WHITE)
    assert img.shape == (3, H, W)
    assert torch.allclose(img, torch.ones(3, H, W), atol=1e-6)


def test_single_gaussian_peak_and_falloff():
    """White Gaussian on black bg: rendered value == accumulated alpha.
    Bright at center, ~0 at the corner, monotonically decreasing outward."""
    cam = make_camera()
    model = make_model(torch.tensor([[0.0, 0.0, -2.0]]),
                       torch.tensor([0.5]), WHITE.unsqueeze(0), torch.tensor([0.99]))
    img = render(model, cam, H, W, BLACK)
    ch = img[0]
    assert ch[32, 32] > 0.9            # near center: alpha ~ opacity
    assert ch[0, 0] < 0.05             # corner: background shows through
    # radial monotonic decrease along the center row
    assert ch[32, 32] >= ch[32, 40] >= ch[32, 55]


def test_opacity_scales_intensity():
    """Higher opacity -> more saturated center (white over black)."""
    cam = make_camera()
    args = (torch.tensor([[0.0, 0.0, -2.0]]), torch.tensor([0.5]), WHITE.unsqueeze(0))
    high = render(make_model(*args, torch.tensor([0.9])), cam, H, W, BLACK)
    low = render(make_model(*args, torch.tensor([0.3])), cam, H, W, BLACK)
    assert high[0, 32, 32] > low[0, 32, 32]


def test_depth_ordering_occludes():
    """Two overlapping on-axis Gaussians: the nearer one dominates the overlap.
    Near=red@z2, far=blue@z5 -> center is red. Swap -> center is blue."""
    cam = make_camera()
    means = torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, -5.0]])
    scales = torch.tensor([0.5, 0.5])
    op = torch.tensor([0.99, 0.99])
    red, blue = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 1.0])

    img = render(make_model(means, scales, torch.stack([red, blue]), op), cam, H, W, BLACK)
    assert img[0, 32, 32] > img[2, 32, 32]            # near red wins

    img2 = render(make_model(means, scales, torch.stack([blue, red]), op), cam, H, W, BLACK)
    assert img2[2, 32, 32] > img2[0, 32, 32]          # near blue wins


def test_gradients_flow_to_parameters():
    """Forward must be differentiable end-to-end for training."""
    cam = make_camera()
    model = make_model(torch.tensor([[0.1, -0.1, -2.0]]),
                       torch.tensor([0.5]), torch.tensor([[0.6, 0.4, 0.2]]),
                       torch.tensor([0.7]))
    render(model, cam, H, W, BLACK).sum().backward()
    for name in ("means", "sh_dc", "logit_opacity", "log_scales"):
        g = getattr(model, name).grad
        assert g is not None and g.abs().sum() > 0, name
