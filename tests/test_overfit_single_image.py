"""Black-box: end-to-end gradient sanity. Run after training/rasterizer changes.

Optimizes a small set of Gaussians to reconstruct one target image rendered from
a frozen "teacher" model (deterministic, guaranteed reachable). Asserts the loss
drops substantially and PSNR climbs measurably.
"""

import math
import torch

from src.cameras import Camera
from src.gaussians import GaussianModel
from src.rasterizer.render import render
from src.training.losses import photometric_loss

DEVICE = torch.device("cpu")
H = W = 48  # small: the Phase-1 renderer is a Python loop

def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = ((pred - target) ** 2).mean()
    # Clamp to prevent log10(0) returning -inf if convergence is perfect
    mse = torch.clamp_min(mse, 1e-8)
    return -10.0 * torch.log10(mse)

def _blobs_model(n: int, seed: int, scale: float = 0.3) -> GaussianModel:
    """Random Gaussians with deliberately large scale so they form visible blobs."""
    torch.manual_seed(seed)
    
    # Use the global DEVICE constant
    m = GaussianModel.from_random(num_points=n, scene_extent=1.3, device=DEVICE)
    
    with torch.no_grad():
        m.log_scales.fill_(math.log(scale))
        
    # Test degree 1 to ensure gradients successfully flow through the sh_rest tensor
    m.active_sh_degree = 1 
    return m

def test_overfit_single_image():
    c2w = torch.eye(4)
    c2w[2, 3] = 4.0
    cam = Camera(c2w=c2w, width=W, height=H, camera_angle_x=math.pi / 2, device=DEVICE)
    bg = torch.ones(3, device=DEVICE)

    # Target: frozen teacher render
    teacher = _blobs_model(n=25, seed=0)
    with torch.no_grad():
        target = render(teacher, cam, H, W, bg).clamp(0, 1)

    # Student: different init, to be optimized
    model = _blobs_model(n=25, seed=1)
    
    opt = torch.optim.Adam([
        {"params": [model.means],         "lr": 2e-3},
        {"params": [model.log_scales],    "lr": 5e-3},
        {"params": [model.quats],         "lr": 1e-3},
        {"params": [model.logit_opacity], "lr": 5e-2},
        {"params": [model.sh_dc],         "lr": 1e-2},
        {"params": [model.sh_rest],       "lr": 5e-4},
    ], eps=1e-15)

    # Cache the initial render to avoid redundant O(N*H*W) passes
    with torch.no_grad():
        init_render = render(model, cam, H, W, bg)
        loss0 = photometric_loss(init_render, target).item()
        psnr0 = psnr(init_render.clamp(0, 1), target).item()

    # Training Loop
    for _ in range(300):
        # Forward pass happens exactly once per iteration
        pred = render(model, cam, H, W, bg)
        loss = photometric_loss(pred, target)
        
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Cache the final render
    with torch.no_grad():
        final_render = render(model, cam, H, W, bg)
        loss_n = photometric_loss(final_render, target).item()
        psnr_n = psnr(final_render.clamp(0, 1), target).item()

    assert loss_n < 0.5 * loss0, f"loss did not drop: {loss0:.4f} -> {loss_n:.4f}"
    assert psnr_n > psnr0 + 3.0, f"psnr did not improve: {psnr0:.2f} -> {psnr_n:.2f}"