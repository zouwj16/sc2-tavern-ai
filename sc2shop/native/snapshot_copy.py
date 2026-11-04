"""Copy native state containers without generic reconstruction per scalar.

Keep the complete mutable graph and its aliases, including retired cards and
pending rewards. This is still a full transactional snapshot, never a shallow
copy, mutation journal or omission of hard-to-copy state.
"""
import copy

from . import state

_ATOMIC = frozenset((type(None), bool, int, float, str, bytes))
_RECORDS = frozenset((state.GameState, state.Unit, state.Card, state.CardRules,
                      state.PendingReward, state.CardChoice, state.ChoiceOption,
                      state.TargetRequest, state.PositionSelection))


def clone_state(value):
    """Copy the complete graph, preserving aliases and recursive containers."""
    return _clone(value, {})


def _clone(value, memo):
    kind = type(value)
    if kind in _ATOMIC:
        return value
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is state.Unit:
        attributes = value.__dict__
        if (len(attributes) == 2 and 'type' in attributes
                and type(attributes['type']) in (str, type(None))
                and type(attributes.get('phantom')) is bool):
            result = object.__new__(kind)
            memo[identity] = result
            attribute_id = id(attributes)
            if attribute_id not in memo:
                memo[attribute_id] = attributes.copy()
            object.__setattr__(result, '__dict__', memo[attribute_id])
            return result
    if kind is list:
        # Long scalar lists (notably reward indices) dominate snapshot copying.
        # Validate every element before using a shallow copy; never infer that a
        # list stayed scalar from an earlier observation or from its field name.
        if len(value) >= 32 and all(map(_ATOMIC.__contains__, map(type, value))):
            result = value.copy()
            memo[identity] = result
            return result
        result = []
        memo[identity] = result
        result.extend([item if type(item) in _ATOMIC else _clone(item, memo) for item in value])
        return result
    if kind is tuple:
        items = [item if type(item) in _ATOMIC else _clone(item, memo) for item in value]
        # A tuple may be reached recursively through one of its mutable members.
        # In that case the inner visit already constructed the canonical copy.
        if identity in memo:
            return memo[identity]
        if all(original is cloned for original, cloned in zip(value, items)):
            return value
        result = tuple(items)
        memo[identity] = result
        return result
    if kind is dict:
        # Player counters and ordinary unit dictionaries contain exact immutable
        # scalars. Inspect every key/value each time, then use the C-level copy.
        # Keep memo entries even here: aliases to record __dict__ are observable.
        if (len(value) >= 16 and all(map(_ATOMIC.__contains__, map(type, value.values())))
                and all(map(_ATOMIC.__contains__, map(type, value)))):
            result = value.copy()
            memo[identity] = result
            return result
        result = {}
        memo[identity] = result
        for key, item in value.items():
            cloned_key = key if type(key) in _ATOMIC else _clone(key, memo)
            result[cloned_key] = item if type(item) in _ATOMIC else _clone(item, memo)
        return result
    if kind in _RECORDS:
        result = object.__new__(kind)
        memo[identity] = result
        # Clone the entire dictionary, including future or extension fields.
        object.__setattr__(result, '__dict__', _clone(value.__dict__, memo))
        return result
    # Exact built-in types above deliberately exclude subclasses. Sets, enums,
    # container subclasses and extensions retain their deepcopy protocols.
    return copy.deepcopy(value, memo)
