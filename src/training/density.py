"""Adaptive density control (Kerbl et al. 2023, §5.2).

From iter 500, every 100 iters until 15k:
  - accumulate mean view-space positional gradient per Gaussian
  - densify where gradient norm > τ (default 2e-4):
      * CLONE small Gaussians (under-reconstruction)
      * SPLIT large Gaussians into 2, divide scale by 1.6 (over-reconstruction)
  - PRUNE Gaussians with opacity < 0.005, and oversized ones
Reset opacity to a low value every 3000 iters to cull floaters.

Operates by adding/removing rows from the GaussianModel tensors and re-syncing
the optimizer state for the new/removed parameters.
"""

from __future__ import annotations


class DensityController:
    def __init__(self) -> None:
        raise NotImplementedError("Phase 1/2: clone/split/prune + opacity reset")
