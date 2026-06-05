"""Gradient debug script: finite-difference / torch.autograd.gradcheck on the
projection + alpha-blend forward for a tiny config (few Gaussians, low res).

Run whenever rasterizer math changes. Not a pytest test — interactive/diagnostic.

Usage: python scripts/debug_gradients.py
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Phase 1: gradcheck projection + blend on a tiny config")


if __name__ == "__main__":
    main()
