"""Black-box: adaptive density control. Run after src/training/density.py changes.

Feeds synthetic per-Gaussian gradients and asserts clone/split/prune change the
Gaussian count as expected, and that optimizer state stays consistent.
"""

import pytest


@pytest.mark.skip(reason="Phase 1/2: implement src/training/density.py")
def test_clone_split_prune_counts():
    raise NotImplementedError
