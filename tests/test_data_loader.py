"""Black-box: NeRF-synthetic loader. Run after src/data/ changes.

Asserts what load_blender_scene actually returns: per-split camera count,
pose/image tensor shapes + dtype, value range, and white-background
compositing of RGBA. (Focal-from-camera_angle_x is cameras.py's job — tested there.)
"""

from pathlib import Path

import pytest
import torch

from src.data.blender import load_blender_scene

DATA_ROOT = Path("data/raw/lego")

# NeRF-synthetic per-split frame counts (Mildenhall et al. 2020).
SPLIT_COUNTS = {"train": 100, "val": 100, "test": 200}


@pytest.mark.skipif(not DATA_ROOT.exists(), reason="lego scene not downloaded")
def test_camera_count_per_split():
    for split, expected in SPLIT_COUNTS.items():
        cameras, images = load_blender_scene(DATA_ROOT, split=split)
        assert cameras.shape[0] == expected, f"{split}: {cameras.shape[0]} != {expected}"
        assert images.shape[0] == expected, f"{split}: {images.shape[0]} != {expected}"


@pytest.mark.skipif(not DATA_ROOT.exists(), reason="lego scene not downloaded")
def test_pose_shape_and_dtype():
    cameras, _ = load_blender_scene(DATA_ROOT, split="train")
    assert cameras.shape == (100, 4, 4)
    assert cameras.dtype == torch.float32
    # Bottom row of every c2w is the homogeneous [0,0,0,1].
    expected_row = torch.tensor([0.0, 0.0, 0.0, 1.0])
    assert torch.allclose(cameras[:, 3, :], expected_row.expand(100, 4))


@pytest.mark.skipif(not DATA_ROOT.exists(), reason="lego scene not downloaded")
def test_image_shape_dtype_and_range():
    _, images = load_blender_scene(DATA_ROOT, split="train")
    # Channels-first (N, 3, H, W), 3 channels after white-composite drops alpha.
    assert images.shape == (100, 3, 800, 800)
    assert images.dtype == torch.float32
    assert images.min() >= 0.0 and images.max() <= 1.0


@pytest.mark.skipif(not DATA_ROOT.exists(), reason="lego scene not downloaded")
def test_white_background_compositing():
    """Corner pixels are always background in NeRF-synthetic (object centered).
    After compositing over white, every corner must be ~1.0 on all channels."""
    _, images = load_blender_scene(DATA_ROOT, split="train")
    corners = torch.stack([
        images[:, :, 0, 0],
        images[:, :, 0, -1],
        images[:, :, -1, 0],
        images[:, :, -1, -1],
    ])  # (4_corners, N, 3)
    assert torch.allclose(corners, torch.ones_like(corners), atol=1e-3)
