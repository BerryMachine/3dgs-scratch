"""Training entry point (Hydra). Thin wrapper: build cfg, run Trainer, exit.

Usage: python scripts/train.py scene=lego
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    raise NotImplementedError("Phase 1/2: instantiate src.training.trainer.Trainer(cfg).train()")


if __name__ == "__main__":
    main()
