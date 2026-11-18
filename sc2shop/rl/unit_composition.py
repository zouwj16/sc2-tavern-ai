"""Terminal army composition by exact unit ID, independent of prices/supply."""
from collections import Counter
from ..native.combat_units import combat_cards

PROTOCOL = 'final-unit-composition-v1'


def measure(env):
    units = [u for _, card in combat_cards(env) for u in card.units]
    return dict(Counter(u.type for u in units if not u.phantom))


def statistics(episodes):
    records = [e.get('final_unit_composition') for e in episodes]
    if not records or any(not isinstance(r, dict) or any(
            not isinstance(k, str) or not k or type(v) is not int or v < 0
            for k, v in r.items()) for r in records):
        return {}
    sums = Counter()
    for row in records:
        sums.update(row)
    total = sum(sums.values())
    return dict(protocol=PROTOCOL, n=len(records),
                counts={k: v / len(records) for k, v in sums.items() if v},
                shares={k: v / total for k, v in sums.items() if v} if total else {})
