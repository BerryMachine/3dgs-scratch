"""Black-box: Camera geometry. Run after src/cameras.py changes.

Covers intrinsics (focal from camera_angle_x), extrinsics (world->view CV
convention + camera-center round-trip), the perspective pixel map, and the
NDC projection (projection_matrix / full_proj_transform). Synthetic cameras
keep these deterministic; one data-backed check uses lego if present.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from src.cameras import Camera

DEVICE = torch.device("cpu")
W = H = 800


def make_camera(c2w, fov_x=math.pi / 2, width=W, height=H):
    return Camera(c2w=c2w, width=width, height=height,
                  camera_angle_x=fov_x, device=DEVICE)


# ----- a non-trivial valid pose: +90° about y, translated. Reused below. -----
C2W = torch.tensor([
    [0.0, 0.0, 1.0, 3.0],
    [0.0, 1.0, 0.0, -2.0],
    [-1.0, 0.0, 0.0, 5.0],
    [0.0, 0.0, 0.0, 1.0],
])


# ---------- intrinsics ----------

def test_focal_from_fov():
    # fov_x = 90° => focal = 0.5*W / tan(45°) = 0.5*W. Closed form, no magic number.
    cam = make_camera(torch.eye(4), fov_x=math.pi / 2)
    assert math.isclose(cam.focal_x, 0.5 * W, rel_tol=1e-6)
    assert cam.focal_x == cam.focal_y                 # square-pixel assumption
    assert (cam.cx, cam.cy) == (W / 2, H / 2)


# ---------- extrinsics ----------

def test_camera_center_maps_to_view_origin():
    """A camera's own world position must land at camera-space (0,0,0).
    This is the strongest single check on inv(c2w) + the GL->CV flip."""
    cam = make_camera(C2W)
    center = cam.camera_center.unsqueeze(0)            # (1,3)
    assert torch.allclose(cam.world_to_camera(center), torch.zeros(1, 3), atol=1e-5)


def test_forward_axis_has_positive_depth_and_hits_center():
    """GL camera looks down -z in its own frame; world-forward = R_c2w @ [0,0,-1].
    A point 2 units ahead must sit at CV cam-space [0,0,+2] and project to (cx,cy)."""
    cam = make_camera(C2W)
    forward = C2W[:3, :3] @ torch.tensor([0.0, 0.0, -1.0])
    p = (cam.camera_center + 2.0 * forward).unsqueeze(0)
    cam_space = cam.world_to_camera(p)
    assert torch.allclose(cam_space, torch.tensor([[0.0, 0.0, 2.0]]), atol=1e-5)
    pix, z = cam.camera_to_pixel(cam_space)
    assert torch.allclose(pix, torch.tensor([[cam.cx, cam.cy]]), atol=1e-4)
    assert z.item() > 0                                # depth sign (CV: +z forward)


def test_optical_axis_hits_principal_point():
    cam = make_camera(torch.eye(4))
    pts_cam = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 5.0]])
    pix, z = cam.camera_to_pixel(pts_cam)
    assert torch.allclose(pix, torch.tensor([[cam.cx, cam.cy]]).expand(2, 2), atol=1e-4)
    assert torch.all(z > 0)


# ---------- NDC projection ----------

def test_projection_matrix_structure():
    cam = make_camera(torch.eye(4), fov_x=math.pi / 2)
    P = cam.projection_matrix
    assert math.isclose(P[0, 0].item(), 1.0 / math.tan(math.pi / 4), rel_tol=1e-6)
    assert P[3, 2].item() == 1.0          # +z-forward convention, matches GL->CV flip
    assert P[2, 3].item() != 0.0          # perspective (not orthographic)


def test_full_proj_ndc_depth_maps_near_and_far_planes():
    """For identity c2w, a world point at [0,0,-d] has CV view depth +d.
    znear -> ndc_z=-1, zfar -> ndc_z=+1, xy on axis -> 0. Clip w == view depth."""
    cam = make_camera(torch.eye(4))
    for d, expected_z in ((cam.znear, -1.0), (cam.zfar, 1.0)):
        clip = cam.full_proj_transform @ torch.tensor([0.0, 0.0, -d, 1.0])
        assert math.isclose(clip[3].item(), d, rel_tol=1e-5)     # w = view-space z
        ndc = clip[:3] / clip[3]
        assert torch.allclose(ndc[:2], torch.zeros(2), atol=1e-5)
        assert math.isclose(ndc[2].item(), expected_z, abs_tol=1e-4)

    mid = cam.full_proj_transform @ torch.tensor([0.0, 0.0, -1.0, 1.0])
    assert -1.0 <= (mid[2] / mid[3]).item() <= 1.0               # in-frustum stays in cube


# ---------- data-backed sanity (skips if lego absent) ----------

LEGO = Path("data/raw/lego")


@pytest.mark.skipif(not (LEGO / "transforms_train.json").exists(),
                    reason="lego scene not downloaded")
def test_focal_and_center_on_real_pose():
    meta = json.loads((LEGO / "transforms_train.json").read_text())
    fov = meta["camera_angle_x"]
    c2w = torch.tensor(meta["frames"][0]["transform_matrix"])
    cam = Camera(c2w=c2w, width=800, height=800, camera_angle_x=fov, device=DEVICE)
    assert math.isclose(cam.focal_x, 0.5 * 800 / math.tan(0.5 * fov), rel_tol=1e-6)
    center = cam.camera_center.unsqueeze(0)
    assert torch.allclose(cam.world_to_camera(center), torch.zeros(1, 3), atol=1e-4)