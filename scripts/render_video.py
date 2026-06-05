"""Render a smooth orbit video from a trained checkpoint (qualitative check).

Usage: python scripts/render_video.py scene=lego checkpoint=<path>
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    raise NotImplementedError("Phase 2: interpolate poses, render frames, write mp4")


if __name__ == "__main__":
    main()
