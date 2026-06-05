"""Gaussian parameter container.

Holds the optimizable 3D Gaussian primitives and their activation functions.
Parameterization follows Kerbl et al. 2023 (arxiv 2308.04079, §4):
  - means:        (N, 3) world-space positions, optimized directly
  - log_scales:   (N, 3) log of per-axis scale (exp activation -> positive scale)
  - quats:        (N, 4) rotation quaternion (normalized -> rotation matrix R)
  - logit_opacity:(N, 1) opacity logit (sigmoid activation -> [0, 1])
  - sh_dc:        (N, 1, 3) degree-0 SH coefficient (base color)
  - sh_rest:      (N, (L+1)^2 - 1, 3) higher-order SH (view-dependent color)

Covariance is built as Σ = R S Sᵀ Rᵀ (never stored explicitly; reconstructed
from scale + rotation to keep it positive semi-definite during optimization).

This module is parameters + activations ONLY. No rendering, no training logic.
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# CONSTANTS

C0 = 0.28209479177387814 # degree-0 SH basis constant

# Helper to init logits
def inverse_sigmoid(X: torch.Tensor):
    return torch.log(X / (1 - X))

# quaternion to rotation matrix
# (w, x, y, z) or (N, 4) -> (N, 3, 3)
# assumes q is normalized
def quat_to_rot(q: torch.Tensor):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = torch.zeros((q.shape[0], 3, 3), device=q.device)

    R[:, 0, 0] = 1.0 - 2.0 * (y**2 + z**2)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x**2 + z**2)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x**2 + y**2)

    return R

class GaussianModel:
    def __init__(self, sh_degree: int = 3):
        self.max_sh_degree = sh_degree
        self.active_sh_degree = 0    # Progressive schedule starts at 0
        
        # Initialized as empty; populated during from_random()
        self.means = torch.empty(0)         # (N,3)
        self.log_scales = torch.empty(0)    # (N,3)
        self.quats = torch.empty(0)         # (N,4)
        self.logit_opacity = torch.empty(0) # (N,1)
        self.sh_dc = torch.empty(0)         # (N,1,3)
        self.sh_rest = torch.empty(0)       # (N,15,3)

    @property
    def scales(self):
        return torch.exp(self.log_scales)
    
    @property
    def opacities(self):
        return torch.sigmoid(self.logit_opacity)
    
    @property
    def rotations(self):
        return F.normalize(self.quats, dim=-1) # normalizing quaternion
    
    # Σ = R S Sᵀ Rᵀ, built not stored
    def covariance(self):
        R = quat_to_rot(self.rotations)   # (N, 3, 3)
        S = torch.diag_embed(self.scales) # (N, 3, 3) diag

        M = R @ S # (N, 3, 3)

        # transposes inner 3x3s
        return M @ M.transpose(1, 2)

    # Random-cube initialization because no COLMAP.
    @classmethod
    def from_random(cls, num_points: int, scene_extent: float, sh_degree: int = 3, device: str = "cpu") -> "GaussianModel":
        instance = cls(sh_degree=sh_degree)

        # 1. Means: Uniformly distributed in cube
        means = (torch.rand((num_points, 3), device=device) * 2.0 - 1.0) * scene_extent

        # 2. Scales: Approximate surrogate radius
        volume = (2.0 * scene_extent) ** 3
        avg_dist = (volume / num_points) ** (1.0 / 3.0)
        log_scales = torch.full((num_points, 3), math.log(avg_dist), device=device)

        # 3. Quats: (w, x, y, z) as [1, 0, 0, 0]
        quats = torch.zeros((num_points, 4), device=device)
        quats[:, 0] = 1.0

        # 4. Opacity: Start semi-transparent to allow multi-view gradients
        start_opacity = 0.1
        logit_val = inverse_sigmoid(torch.tensor([start_opacity], device=device))
        logit_opacity = logit_val.repeat(num_points, 1)

        # 5. SH DC: Base color constrained
        random_color = torch.rand((num_points, 1, 3), device=device) * 0.6 + 0.2
        sh_dc = (random_color - 0.5) / C0

        # 6. SH Rest: Higher-order view dependence starts at 0
        num_sh_coeffs = (sh_degree + 1) ** 2
        sh_rest = torch.zeros((num_points, num_sh_coeffs - 1, 3), device=device)
        
        # Wrap all tensors as nn.Parameter to track gradients
        instance.means = nn.Parameter(means.requires_grad_(True))
        instance.log_scales = nn.Parameter(log_scales.requires_grad_(True))
        instance.quats = nn.Parameter(quats.requires_grad_(True))
        instance.logit_opacity = nn.Parameter(logit_opacity.requires_grad_(True))
        instance.sh_dc = nn.Parameter(sh_dc.requires_grad_(True))
        instance.sh_rest = nn.Parameter(sh_rest.requires_grad_(True))
        
        return instance
    
