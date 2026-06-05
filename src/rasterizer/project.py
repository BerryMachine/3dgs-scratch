"""Project 3D Gaussians to 2D screen-space Gaussians (EWA splatting).

3D covariance:   Σ = R S Sᵀ Rᵀ   (R from quaternion, S = diag(scale))
2D covariance:   Σ' = J W Σ Wᵀ Jᵀ
  W = world->view rotation, J = Jacobian of perspective projection at the mean.
References: Zwicker et al. 2001 (EWA Volume Splatting); Kerbl et al. 2023 §6.

Returns 2D means (pixel coords), 2D covariances, and depths for sorting.
Phase 1 is pure PyTorch — autograd supplies the backward pass.

Inputs: gaussians.means (N,3), gaussians.covariance (N,3,3), 
        and a Camera (with R, t, world_to_camera, camera_to_pixel, focal_x/y, cx/cy, znear).
Outputs (for render.py): means2d (N,2), depths (N,), conic (N,3), radii (N,), visible (N,) bool.
"""

from __future__ import annotations
import torch
import math

def project_gaussians(model, camera):
    """
    Projects 3D Gaussian parameters to 2D screen space.
    
    Args:
        model: GaussianModel instance containing means and covariance() method.
        camera: Camera instance with extrinsics and intrinsics.
        
    Returns:
        means2d: (N, 2) pixel coordinates for the splat centers.
        depths: (N,) depth (Z) in camera space.
        conic: (N, 3) inverted 2D covariance parameters (A, B, C).
        radii: (N,) 3-sigma bounding box radius in pixels.
        visible: (N,) boolean mask of Gaussians surviving frustum culling.
    """
    means3d = model.means
    N = means3d.shape[0]
    device = means3d.device
    dtype = means3d.dtype
    
    # -------------------------------------------------------------------------
    # 1. World to Camera Space & Honest Culling
    # -------------------------------------------------------------------------
    t_cam = camera.world_to_camera(means3d)     # (N, 3)
    tz = t_cam[:, 2]
    
    # Cull strictly behind or exactly on the near plane
    visible = tz > camera.znear
    
    # Extract only visible points to prevent division-by-zero NaNs in the graph
    t_cam_valid = t_cam[visible]
    tz_valid = tz[visible]
    tx_valid = t_cam_valid[:, 0]
    ty_valid = t_cam_valid[:, 1]
    
    # Extract visible 3D covariances
    cov3d_valid = model.covariance()[visible]   # (V, 3, 3)
    
    # -------------------------------------------------------------------------
    # 2. Project valid means to 2D pixel space
    # -------------------------------------------------------------------------
    means2d_valid, depths_valid = camera.camera_to_pixel(t_cam_valid)
    
    # -------------------------------------------------------------------------
    # 3. Compute Per-Gaussian Jacobian (J)
    # -------------------------------------------------------------------------
    # Clamping limits: 1.3 * tan(fov/2) == 1.3 * cx / focal_x
    limx = 1.3 * camera.cx / camera.focal_x
    limy = 1.3 * camera.cy / camera.focal_y
    
    tx_clamped = torch.clamp(tx_valid, min=-limx * tz_valid, max=limx * tz_valid)
    ty_clamped = torch.clamp(ty_valid, min=-limy * tz_valid, max=limy * tz_valid)
    
    V = t_cam_valid.shape[0]
    J = torch.zeros((V, 2, 3), device=device, dtype=dtype)
    
    J[:, 0, 0] = camera.focal_x / tz_valid
    J[:, 0, 2] = -(camera.focal_x * tx_clamped) / (tz_valid * tz_valid)
    J[:, 1, 1] = camera.focal_y / tz_valid
    J[:, 1, 2] = -(camera.focal_y * ty_clamped) / (tz_valid * tz_valid)
    
    # -------------------------------------------------------------------------
    # 4. Covariance to Camera Space (W * Sigma * W^T)
    # -------------------------------------------------------------------------
    # R is (3, 3). Expand it to (V, 3, 3) for batched matrix multiplication
    R = camera.R.unsqueeze(0).expand(V, -1, -1)
    cov_cam = R @ cov3d_valid @ R.transpose(-1, -2)
    
    # -------------------------------------------------------------------------
    # 5. Project Covariance to 2D & Apply Low-Pass Filter
    # -------------------------------------------------------------------------
    # cov2d = J @ cov_cam @ J^T
    cov2d = J @ cov_cam @ J.transpose(-1, -2)   # (V, 2, 2)
    
    # Dilation: Anti-aliasing to guarantee at least ~1px footprint
    cov2d[:, 0, 0] += 0.3
    cov2d[:, 1, 1] += 0.3
    
    # -------------------------------------------------------------------------
    # 6. Invert 2D Covariance for the Conic (A, B, C)
    # -------------------------------------------------------------------------
    a = cov2d[:, 0, 0]
    b = cov2d[:, 0, 1]
    c = cov2d[:, 1, 1]
    
    det = (a * c) - (b * b)
    # Clamp determinant for numerical stability before division
    det_safe = torch.clamp_min(det, 1e-6)
    
    conic_valid = torch.stack([c / det_safe, -b / det_safe, a / det_safe], dim=-1)
    
    # -------------------------------------------------------------------------
    # 7. Calculate Radius (3-sigma extent)
    # -------------------------------------------------------------------------
    mid = 0.5 * (a + c)
    # Clamp the inner square root value to >= 0.1 to avoid complex numbers
    lambda_max = mid + torch.sqrt(torch.clamp_min(mid * mid - det, 0.1))
    
    radii_valid = torch.ceil(3.0 * torch.sqrt(lambda_max))
    
    # -------------------------------------------------------------------------
    # 8. Reconstruct Full Tensors for Density Control & Gradients
    # -------------------------------------------------------------------------
    # Create zeroed tensors of shape N, then scatter the valid computations back in.
    # PyTorch Autograd natively tracks masked assignments.
    
    means2d = torch.zeros((N, 2), device=device, dtype=dtype)
    means2d[visible] = means2d_valid
    
    depths = torch.zeros(N, device=device, dtype=dtype)
    depths[visible] = depths_valid
    
    conic = torch.zeros((N, 3), device=device, dtype=dtype)
    conic[visible] = conic_valid
    
    radii = torch.zeros(N, device=device, dtype=dtype)
    radii[visible] = radii_valid
    
    return means2d, depths, conic, radii, visible