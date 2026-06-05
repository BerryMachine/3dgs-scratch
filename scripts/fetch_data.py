"""Download the NeRF-synthetic (Blender) dataset into data/raw/.

The 8-scene set (~700 MB: chair, drums, ficus, hotdog, lego, materials, mic, ship)
is distributed as nerf_synthetic.zip via the original NeRF release.
Entry point only — implement download + extract + integrity check in Phase 0.

Usage: python scripts/fetch_data.py
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("Phase 0: download + extract nerf_synthetic into data/raw/")


if __name__ == "__main__":
    main()
