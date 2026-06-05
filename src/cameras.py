"""Camera model for NeRF-synthetic (Blender) scenes.

Intrinsics from camera_angle_x (horizontal FOV). focal = 0.5 * W / tan(0.5 * camera_angle_x)
Extrinsics: world->view from inv(c2w), converted OpenGL(-z fwd) -> CV(+z fwd, y down).

How to use this in /src/rasterizer/project.py:

# Inside project.py
pts_cam = camera.world_to_camera(model.means)

# 1. Honest Culling: Create a mask of points strictly in front of the near plane
valid_depth_mask = pts_cam[:, 2] >= camera.znear

# 2. Slice your tensors to keep ONLY the valid points
safe_pts_cam = pts_cam[valid_depth_mask]

# 3. Pass only the clean data to the projection math
points_2d, depths = camera.camera_to_pixel(safe_pts_cam)
"""

from __future__ import annotations
import math
import torch
from dataclasses import dataclass, field

# OpenGL/Blender camera (look -z, up +y) -> CV camera (look +z, y down).
_GL_TO_CV = torch.tensor([
    [1.0,  0.0,  0.0, 0.0],
    [0.0, -1.0,  0.0, 0.0],
    [0.0,  0.0, -1.0, 0.0],
    [0.0,  0.0,  0.0, 1.0]
])

def get_projection_matrix(znear: float, zfar: float, fov_x: float, fov_y: float, device: torch.device) -> torch.Tensor:
    tan_half_fov_x = math.tan(0.5 * fov_x)
    tan_half_fov_y = math.tan(0.5 * fov_y)

    P = torch.zeros((4, 4), device=device)
    P[0, 0] = 1.0 / tan_half_fov_x
    P[1, 1] = 1.0 / tan_half_fov_y
    P[2, 2] = (zfar + znear) / (zfar - znear)
    P[2, 3] = -(2.0 * zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    return P

@dataclass
class Camera:
    c2w: torch.Tensor     # (4,4) camera-to-world from transforms_*.json
    width: int
    height: int
    camera_angle_x: float # horizontal FOV in radians (scene-level in the json)
    device: torch.device
    znear: float = 0.01
    zfar: float = 100.0

    # derived (filled in __post_init__)
    world_view: torch.Tensor = field(init=False)      # (4,4) world->view, CV convention
    projection_matrix: torch.Tensor = field(init=False) # (4,4) view->NDC
    full_proj_transform: torch.Tensor = field(init=False) # (4,4) world->NDC
    
    R: torch.Tensor = field(init=False)               # (3,3) view rotation
    t: torch.Tensor = field(init=False)               # (3,)  view translation
    camera_center: torch.Tensor = field(init=False)   # (3,)  world pos (CRITICAL FOR SH)

    def __post_init__(self) -> None:
        # Enforce device consistency immediately
        self.c2w = self.c2w.to(self.device)
        gl_to_cv = _GL_TO_CV.to(self.device)

        # --- intrinsics ---
        self.focal_x = 0.5 * self.width / math.tan(0.5 * self.camera_angle_x)
        self.focal_y = self.focal_x                       # square pixels
        self.cx = self.width * 0.5
        self.cy = self.height * 0.5
        
        # --- extrinsics: Camera Center ---
        # The camera's origin in world space is directly in the c2w translation column.
        self.camera_center = self.c2w[:3, 3].clone()

        # --- extrinsics: world->view in CV convention ---
        # Using analytical inversion for rigid transform
        R_c2w = self.c2w[:3, :3]
        t_c2w = self.c2w[:3, 3]
        
        w2c = torch.eye(4, device=self.device)
        w2c[:3, :3] = R_c2w.transpose(0, 1)
        w2c[:3, 3] = -R_c2w.transpose(0, 1) @ t_c2w
        
        self.world_view = gl_to_cv @ w2c                  # (4,4)
        self.R = self.world_view[:3, :3]                  # used by EWA
        self.t = self.world_view[:3, 3]

        # --- projections (Setup for standard 3DGS pipeline) ---
        self.projection_matrix = get_projection_matrix(
            self.znear, self.zfar, self.camera_angle_x, self.camera_angle_x, self.device
        )
        self.full_proj_transform = self.projection_matrix @ self.world_view

    # (N,3) world -> (N,3) camera space (+z forward).
    def world_to_camera(self, pts: torch.Tensor) -> torch.Tensor:
        return pts @ self.R.transpose(-1, -2) + self.t

    # (N,3) camera -> ((N,2) pixel coords, (N,) depth).
    # CRITICAL: Caller (project.py) MUST perform frustum culling (z >= znear)
    def camera_to_pixel(self, pts_cam: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = pts_cam[:, 2]
        u = self.focal_x * pts_cam[:, 0] / z + self.cx
        v = self.focal_y * pts_cam[:, 1] / z + self.cy
        
        return torch.stack([u, v], dim=-1), z