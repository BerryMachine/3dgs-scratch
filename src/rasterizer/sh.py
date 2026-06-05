"""Spherical harmonics -> view-dependent RGB.

Evaluates real SH basis up to degree L (default 3 -> 16 coeffs/channel) for each
Gaussian given the viewing direction (Gaussian mean - camera center, normalized).
Degree is warmed up during training (0 -> 3, +1 every 1000 iters; Kerbl §5.3).

How to use in /src/rasterizer/project.py:

# 1. Combine DC and Rest into one tensor: (N, 1, 3) + (N, 15, 3) -> (N, 16, 3)
all_coeffs = torch.cat([model.sh_dc, model.sh_rest], dim=1)

# 2. Compute normalized world-space directions
# camera.camera_center was extracted from c2w in your cameras.py!
dirs = F.normalize(model.means - camera.camera_center, dim=-1)

# 3. Evaluate the raw SH polynomials
raw_rgb = eval_sh(model.active_sh_degree, all_coeffs, dirs)

# 4. Apply the offset and clamp strictly above 0
final_rgb = torch.clamp_min(raw_rgb + 0.5, 0.0)
"""



from __future__ import annotations
import torch

# Exact SH polynomial constants from graphdeco-inria / Plenoxels
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [
    1.0925484305920792, 
    -1.0925484305920792, 
    0.31539156525252005,
    -1.0925484305920792, 
    0.5462742152960396
]
C3 = [
    -0.5900435899266435, 
    2.890611442640554, 
    -0.4570457994644658,
    0.3731763325901154, 
    -0.4570457994644658, 
    1.445305721320277,
    -0.5900435899266435
]

#Evaluate SH coefficients at viewing directions -> (N, 3) RGB.
#    Args:
#        degree: The active SH degree (0 to 3).
#        sh_coeffs: (N, C, 3) tensor containing both DC and rest coefficients.
#        dirs: (N, 3) normalized viewing directions in WORLD space.
        
#    Returns:
#        (N, 3) tensor of evaluated RGB colors (before +0.5 offset and clamping).
def eval_sh(degree: int, sh_coeffs: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:

    # --- Guardrails ---
    """
    assert 0 <= degree <= 3, f"Degree must be between 0 and 3, got {degree}"
    assert sh_coeffs.shape[1] >= (degree + 1) ** 2, \
        f"Coefficients tensor has size {sh_coeffs.shape[1]} along dimension 1, " \
        f"but need at least {(degree + 1) ** 2} for degree {degree}"
    """

    # Degree 0 (Base Color / DC term)
    result = C0 * sh_coeffs[:, 0, :]
    
    if degree > 0:
        # Slicing keeps the shape as (N, 1) to broadcast correctly against (N, 3)
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        
        # Degree 1
        result = result - (C1 * y * sh_coeffs[:, 1, :]) \
                        + (C1 * z * sh_coeffs[:, 2, :]) \
                        - (C1 * x * sh_coeffs[:, 3, :])
                        
        if degree > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            
            # Degree 2
            result = result + (C2[0] * xy * sh_coeffs[:, 4, :]) \
                            + (C2[1] * yz * sh_coeffs[:, 5, :]) \
                            + (C2[2] * (2.0 * zz - xx - yy) * sh_coeffs[:, 6, :]) \
                            + (C2[3] * xz * sh_coeffs[:, 7, :]) \
                            + (C2[4] * (xx - yy) * sh_coeffs[:, 8, :])
                            
            if degree > 2:
                # Degree 3
                result = result + (C3[0] * y * (3.0 * xx - yy) * sh_coeffs[:, 9, :]) \
                                + (C3[1] * xy * z * sh_coeffs[:, 10, :]) \
                                + (C3[2] * y * (4.0 * zz - xx - yy) * sh_coeffs[:, 11, :]) \
                                + (C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh_coeffs[:, 12, :]) \
                                + (C3[4] * x * (4.0 * zz - xx - yy) * sh_coeffs[:, 13, :]) \
                                + (C3[5] * z * (xx - yy) * sh_coeffs[:, 14, :]) \
                                + (C3[6] * x * (xx - 3.0 * yy) * sh_coeffs[:, 15, :])
                                
    return result