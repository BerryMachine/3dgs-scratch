"""Black-box: EWA 3D->2D projection. Run after src/rasterizer/project.py changes.

Uses an identity-pose camera (world_view = diag(1,-1,-1,1)) so a world point
(0,0,-d) sits at camera-space (0,0,+d), making projections analytic. Verifies
pixel projection, the conic (inverse 2D covariance), frustum culling, radius
monotonicity, and that the autograd graph stays intact for density control.

NOTE: requires project.py to read model.covariance (property) not call it.
"""

import math

import torch

from src.cameras import Camera
from src.gaussians import GaussianModel
from src.rasterizer.project import project_gaussians

DEVICE = torch.device("cpu")
FOV = math.pi / 2          # focal = 0.5*800/tan(45deg) = 400; cx = cy = 400


def make_camera() -> Camera:
    return Camera(c2w=torch.eye(4), width=800, height=800,
                  camera_angle_x=FOV, device=DEVICE)


def make_model(means: torch.Tensor, scales: torch.Tensor) -> GaussianModel:
    """Isotropic Gaussians (identity rotation) at `means` with per-point `scales`.
    means: (N,3); scales: (N,) world-space std along each axis."""
    n = means.shape[0]
    m = GaussianModel(sh_degree=3)
    m.means = torch.nn.Parameter(means.clone())
    m.log_scales = torch.nn.Parameter(torch.log(scales).unsqueeze(-1).expand(n, 3).contiguous())
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0                      # identity quaternion (w,x,y,z)
    m.quats = torch.nn.Parameter(quats)
    return m


def test_output_shapes_and_types():
    cam = make_camera()
    means = torch.tensor([[0.0, 0.0, -2.0], [0.1, -0.2, -3.0], [0.0, 0.0, -1.5]])
    model = make_model(means, torch.full((3,), 0.05))
    means2d, depths, conic, radii, visible = project_gaussians(model, cam)
    assert means2d.shape == (3, 2)
    assert depths.shape == (3,)
    assert conic.shape == (3, 3)
    assert radii.shape == (3,)
    assert visible.shape == (3,) and visible.dtype == torch.bool


def test_on_axis_projects_to_principal_point():
    """A Gaussian on the optical axis at depth d lands at (cx, cy) with depth d."""
    cam = make_camera()
    model = make_model(torch.tensor([[0.0, 0.0, -2.0]]), torch.tensor([0.05]))
    means2d, depths, _, _, visible = project_gaussians(model, cam)
    assert bool(visible[0])
    assert torch.allclose(means2d[0], torch.tensor([cam.cx, cam.cy]), atol=1e-4)
    assert math.isclose(depths[0].item(), 2.0, abs_tol=1e-5)


def test_isotropic_gives_circular_conic():
    """An isotropic 3D Gaussian on-axis projects to a circle: B=0, A=C."""
    cam = make_camera()
    model = make_model(torch.tensor([[0.0, 0.0, -2.0]]), torch.tensor([0.05]))
    _, _, conic, _, _ = project_gaussians(model, cam)
    a, b, c = conic[0]
    assert torch.allclose(b, torch.zeros(()), atol=1e-7)
    assert torch.allclose(a, c, atol=1e-7)


def test_conic_matches_closed_form_inverse():
    """For the on-axis isotropic case the 2D covariance is diagonal:
        v = (focal/z)^2 * s^2 + 0.3   (the 0.3 is the low-pass dilation),
    so the conic (its inverse) must be diag(1/v, 1/v), off-diagonal 0."""
    cam = make_camera()
    s, z = 0.05, 2.0
    model = make_model(torch.tensor([[0.0, 0.0, -z]]), torch.tensor([s]))
    _, _, conic, _, _ = project_gaussians(model, cam)
    v = (cam.focal_x / z) ** 2 * s ** 2 + 0.3
    a, b, c = conic[0]
    assert math.isclose(a.item(), 1.0 / v, rel_tol=1e-5)
    assert math.isclose(c.item(), 1.0 / v, rel_tol=1e-5)
    assert abs(b.item()) < 1e-7


def test_behind_camera_is_culled():
    """A Gaussian behind the camera (world +z -> camera-space -z) is invisible
    and its scattered outputs are left at zero."""
    cam = make_camera()
    model = make_model(torch.tensor([[0.0, 0.0, 2.0]]), torch.tensor([0.05]))
    means2d, depths, conic, radii, visible = project_gaussians(model, cam)
    assert not bool(visible[0])
    assert torch.allclose(means2d[0], torch.zeros(2))
    assert torch.allclose(conic[0], torch.zeros(3))
    assert radii[0].item() == 0.0


def test_radius_increases_with_scale():
    """Bigger 3D Gaussians produce bigger screen-space radii (same depth)."""
    cam = make_camera()
    means = torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, -2.0]])
    model = make_model(means, torch.tensor([0.02, 0.10]))
    _, _, _, radii, visible = project_gaussians(model, cam)
    assert bool(visible[0]) and bool(visible[1])
    assert radii[1] > radii[0]


def test_radius_decreases_with_depth():
    """Same Gaussian farther away projects to a smaller radius."""
    cam = make_camera()
    means = torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, -8.0]])
    model = make_model(means, torch.full((2,), 0.05))
    _, _, _, radii, _ = project_gaussians(model, cam)
    assert radii[1] < radii[0]


def test_gradients_flow_to_means():
    """means2d must stay in the autograd graph: density control reads its grad
    (the view-space position gradient vs grad_threshold)."""
    cam = make_camera()
    means = torch.tensor([[0.0, 0.0, -2.0], [0.3, 0.1, -3.0]])
    model = make_model(means, torch.full((2,), 0.05))
    means2d, _, conic, _, visible = project_gaussians(model, cam)
    (means2d.sum() + conic.sum()).backward()
    assert model.means.grad is not None
    # Visible Gaussians must receive nonzero position gradient.
    assert model.means.grad[visible].abs().sum() > 0
