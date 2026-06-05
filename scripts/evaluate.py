"""Evaluation entry point (Hydra). Load a checkpoint, render the test split,
report PSNR / SSIM / LPIPS.

Usage: python scripts/evaluate.py scene=lego checkpoint=<path>
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    raise NotImplementedError("Phase 2: load ckpt, render test split, report metrics")


if __name__ == "__main__":
    main()
