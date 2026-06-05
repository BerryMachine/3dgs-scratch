"""Differentiable rasterization: depth-sort + front-to-back alpha blending.

Per pixel, accumulate color front-to-back over depth-sorted Gaussians (Kerbl Eq. 3):
    C = Σ_i c_i α_i Π_{j<i} (1 - α_j)
    α_i = o_i * exp(-0.5 * dᵀ Σ'⁻¹ d),  d = pixel - mean2d_i

Phase 1: pure-PyTorch, evaluate-all-Gaussians-per-pixel (capped N + resolution),
correctness over speed; autograd handles the backward pass. Phase 2 swaps this
for a fast tiled rasterizer (mechanism TBD — see PROJECT.md Open Questions).
"""

from __future__ import annotations
import torch
import torch.nn.functional as F

from src.rasterizer.project import project_gaussians
from src.rasterizer.sh import eval_sh

def render(model, camera, height: int, width: int, background: torch.Tensor) -> torch.Tensor:
    """
    Renders a scene from a specific camera viewpoint.
    
    Args:
        model: GaussianModel instance.
        camera: Camera instance containing scene extrinsics/intrinsics.
        height: Target image height in pixels.
        width: Target image width in pixels.
        background: (3,) tensor representing background color (e.g., [1.0, 1.0, 1.0]).
        
    Returns:
        (3, H, W) tensor representing the final rendered image.
    """
    device = model.means.device
    background = background.to(device)

    # -------------------------------------------------------------------------
    # 1. Geometry Pipeline & Frustum Culling
    # -------------------------------------------------------------------------
    means2d, depths, conic, radii, visible = project_gaussians(model, camera)

    # -------------------------------------------------------------------------
    # 2. View-Dependent Color Evaluation (Spherical Harmonics)
    # -------------------------------------------------------------------------
    # Combine DC and Rest coefficients: (N, 1, 3) + (N, 15, 3) -> (N, 16, 3)
    all_coeffs = torch.cat([model.sh_dc, model.sh_rest], dim=1)
    
    # Compute normalized world-space viewing directions pointing from camera to Gaussian
    dirs = F.normalize(model.means - camera.camera_center, dim=-1)
    
    # Evaluate raw SH values, apply normalization offset (+0.5), and lower-bound clip
    colors = torch.clamp_min(eval_sh(model.active_sh_degree, all_coeffs, dirs) + 0.5, 0.0)
    
    # Extract opacities and eliminate trailing dimension: (N, 1) -> (N,)
    opacities = model.opacities.squeeze(-1)

    # -------------------------------------------------------------------------
    # 3. Sort Visible Gaussians Front-to-Back
    # -------------------------------------------------------------------------
    # Extract indices of items that survived frustum culling
    valid_indices = visible.nonzero(as_tuple=True)[0]
    
    # Sort those valid indices by ascending depth (closest objects first)
    sort_order = valid_indices[torch.argsort(depths[valid_indices])]

    # -------------------------------------------------------------------------
    # 4. Initialize Pixel Coordinate Grid
    # -------------------------------------------------------------------------
    # The +0.5 offset aligns perfectly with the center of each pixel element, 
    # ensuring consistency with the principal offsets (cx, cy) in project.py
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device) + 0.5,
        torch.arange(width, device=device) + 0.5,
        indexing="ij"
    )

    # -------------------------------------------------------------------------
    # 5. Alpha-Over Blending Compositing Loop
    # -------------------------------------------------------------------------
    T = torch.ones((height, width), device=device)  # Initial transmittance is 1.0
    out = torch.zeros((height, width, 3), device=device)

    for i in sort_order:
        # Distance vectors from pixel coordinate to current Gaussian's 2D center
        dx = xs - means2d[i, 0]
        dy = ys - means2d[i, 1]
        
        A, B, C = conic[i]
        
        # Evaluate exponent value for the 2D Gaussian density distribution
        power = -0.5 * (A * dx * dx + 2.0 * B * dx * dy + C * dy * dy)
        
        # Calculate local pixel alpha, capped at 0.99 to prevent gradient death
        alpha = torch.clamp_max(opacities[i] * torch.exp(power), 0.99)
        
        # Skip operations for points that are fully transparent to optimize speed
        # if torch.max(alpha) < 1.0 / 255.0: continue

        # Accumulate color: out = out + (T * alpha) * color
        # unsqueeze(-1) allows the 2D (H, W) mask to cleanly broadcast over the 3 color channels
        out = out + (T * alpha).unsqueeze(-1) * colors[i]
        
        # Update remaining transmittance for subsequent depths
        T = T * (1.0 - alpha)

    # Composite the structural background using the final remaining transparency
    out = out + T.unsqueeze(-1) * background

    # Permute layout from (H, W, 3) to standard deep learning format (3, H, W)
    return out.permute(2, 0, 1)