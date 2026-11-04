"""Precomputed unit-race reward weights; never change economic unit values."""
from collections.abc import Mapping
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType

RACES = ('terran', 'protoss', 'zerg', 'neutral', 'infested_terran', 'other')
DEFAULT_COEFFICIENTS = dict.fromkeys(RACES, 1.0)


def normalize(coefficients=None):
    if coefficients is None:
        return dict(DEFAULT_COEFFICIENTS)
    if not isinstance(coefficients, Mapping) or set(coefficients) - set(RACES):
        raise ValueError('Unknown race_power_coefficients; expected ' + ', '.join(RACES))
    result = dict(DEFAULT_COEFFICIENTS)
    for race, value in coefficients.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('Race power coefficients must be finite nonnegative numbers')
        result[race] = float(value)
    return result


@lru_cache(maxsize=1)
def unit_races():
    from .rules import CATALOG_SHA256, load_rules
    path = Path(__file__).parent / 'data/unit-races-v1.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('Unit race metadata fingerprint mismatch')
    data = json.loads(raw)
    if data['version'] != 1 or data['catalog_sha256'] != CATALOG_SHA256:
        raise ValueError('Unit race metadata belongs to different rules')
    if set(data['units']) != set(load_rules().units) or set(data['units'].values()) - set(RACES):
        raise ValueError('Incomplete unit race metadata')
    return MappingProxyType(data['units'])


@lru_cache(maxsize=128)
def weighted_values(coefficients):
    from .rules import load_rules
    values = load_rules().reward_unit_values
    # Identity path keeps the original integer values and exact arithmetic.
    if all(value == 1.0 for value in coefficients):
        return values
    factors = dict(zip(RACES, coefficients))
    races = unit_races()
    result = {unit: value * factors[races[unit]] for unit, value in values.items()}
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError('Race power coefficients overflow unit values')
    return MappingProxyType(result)
