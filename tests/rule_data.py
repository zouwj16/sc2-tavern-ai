"""Skip tests that need the local rule bundle when it has not been built.

The bundle and the native metadata derived from it come from the user's own
map and are not distributed (docs/RULE_DATA.md). Where both exist, as in the
development repository, every decorated test runs as before.
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
AVAILABLE = ((ROOT/'sc2shop/rules/extracted/MapScript.galaxy').is_file()
             and (ROOT/'sc2shop/native/data/rules-v1.json').is_file())
requires_rule_data = unittest.skipUnless(AVAILABLE, 'needs the local rule bundle; see docs/RULE_DATA.md')


def exact(left, right):
    """Recursive bit-exact equality for tensors, arrays, dataclasses and containers."""
    from collections.abc import Mapping
    from dataclasses import fields, is_dataclass
    import numpy as np
    import torch
    if torch.is_tensor(left): return torch.is_tensor(right) and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray): return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if is_dataclass(left):
        return type(left) is type(right) and all(exact(getattr(left, f.name), getattr(right, f.name)) for f in fields(left))
    if isinstance(left, Mapping): return isinstance(right, Mapping) and left.keys() == right.keys() and all(exact(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)): return type(left) is type(right) and len(left) == len(right) and all(exact(a, b) for a, b in zip(left, right))
    return left == right
