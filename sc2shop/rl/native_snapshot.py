"""JSON data codec for versioned native training snapshots; no executable data."""
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import NamedTuple


_SCALARS = frozenset((type(None), str, bool, int, float))
_MAX_DEPTH = 64
_MAX_NODES = 250000


class _Record(NamedTuple):
    cls: type
    fields: tuple
    field_set: frozenset


@lru_cache(maxsize=1)
def _records():
    """One immutable wire schema, initialized lazily to avoid import cycles."""
    from ..native import state
    from .native_environment import TrainingSnapshot, EntryRewardSnapshot, TavernRewardSnapshot, FreezeCommitmentSnapshot, PowerScoringSnapshot, PowerFloorSnapshot
    from ..native.pool import PoolSnapshot
    from .live_environment import LiveRuleSnapshot
    names = ('Unit', 'CardRules', 'Card', 'GameState', 'PendingReward', 'CardChoice',
             'ChoiceOption', 'TargetRequest', 'PositionSelection', 'Snapshot')
    records = {}
    for cls in [getattr(state, name) for name in names] + [TrainingSnapshot, EntryRewardSnapshot, TavernRewardSnapshot, FreezeCommitmentSnapshot, PowerScoringSnapshot, PowerFloorSnapshot, PoolSnapshot, LiveRuleSnapshot]:
        field_names = tuple(field.name for field in fields(cls))
        records[cls.__name__] = _Record(cls, field_names, frozenset(field_names))
    return MappingProxyType(records)


def encode(value):
    records = _records()
    from ..native.state import TargetKind

    def visit(item):
        # Most snapshot nodes are plain counters. Exact types keep enum and
        # dataclass-subclass handling on the validated paths below.
        kind = type(item)
        if kind in _SCALARS:
            return item
        if is_dataclass(item):
            record = records.get(kind.__name__)
            if record is None or record.cls is not kind:
                raise ValueError('Unknown snapshot record')
            return {'record': kind.__name__, 'fields': {name: visit(getattr(item, name)) for name in record.fields}}
        if isinstance(item, Enum):
            if not isinstance(item, TargetKind):
                raise ValueError('Unknown snapshot enum')
            return {'enum': 'TargetKind', 'value': item.value}
        if isinstance(item, tuple):
            return {'tuple': [visit(x) for x in item]}
        if isinstance(item, set):
            return {'set': [visit(x) for x in sorted(item)]}
        if isinstance(item, (dict, MappingProxyType)):
            return {'mapping': [[visit(key), visit(x)] for key, x in item.items()]}
        if isinstance(item, list):
            return [visit(x) for x in item]
        if isinstance(item, (str, bool, int, float)):
            return item
        raise ValueError('Unknown snapshot value: '+kind.__name__)

    return visit(value)


def decode(value):
    records = _records()
    from ..native.state import TargetKind
    nodes = [0]
    def visit(item, depth=0):
        nodes[0] += 1
        if depth > _MAX_DEPTH or nodes[0] > _MAX_NODES:
            raise ValueError('Snapshot data exceeds bounds')
        if type(item) in _SCALARS:
            return item
        if isinstance(item, list):
            return [visit(x, depth+1) for x in item]
        if isinstance(item, dict):
            if set(item) == {'record', 'fields'}:
                record = records.get(item['record'])
                if record is None or set(item['fields']) != record.field_set:
                    raise ValueError('Unknown snapshot record or fields')
                return record.cls(**{key: visit(x, depth+1) for key, x in item['fields'].items()})
            if set(item) == {'enum', 'value'} and item['enum'] == 'TargetKind':
                return TargetKind(item['value'])
            if set(item) == {'tuple'}:
                return tuple(visit(x, depth+1) for x in item['tuple'])
            if set(item) == {'set'}:
                return set(visit(x, depth+1) for x in item['set'])
            if set(item) == {'mapping'}:
                pairs = [(visit(k, depth+1), visit(v, depth+1)) for k,v in item['mapping']]
                result = dict(pairs)
                if len(result) != len(pairs):
                    raise ValueError('Duplicate snapshot mapping key')
                return result
            raise ValueError('Unknown snapshot data tag')
        if item is None or isinstance(item, (str, bool, int, float)):
            return item
        raise ValueError('Unknown snapshot data type')
    return visit(value)
