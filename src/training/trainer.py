"""Training loop.

Per-parameter-group Adam (graphdeco defaults):
  position 1.6e-4 -> 1.6e-6 exp decay, SH-DC 2.5e-3, SH-rest /20,
  opacity 0.05, scaling 5e-3, rotation 1e-3.
30k iters; SH degree warm-up (0->3, +1 / 1000 iters); periodic eval + W&B logging;
invokes DensityController on the §5.2 schedule.

Orchestration ONLY — math lives in rasterizer/, gaussians/, losses/, density/.
"""

from __future__ import annotations


class Trainer:
    def __init__(self, cfg) -> None:
        raise NotImplementedError("Phase 1/2: training loop + optimizer groups")

    def train(self) -> None:
        raise NotImplementedError
