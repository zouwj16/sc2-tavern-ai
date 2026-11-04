"""Army-wide Hyperion reward value: configurable full-value count, then half.

Share the retained fraction across cards so moving ships cannot evade the rule.
Economic values and observations keep their original tables.
"""
UNIT = 'SJHyperion'
FULL_COUNT = 1
EXCESS_VALUE = .5


def factor(count, full_count=FULL_COUNT):
    return (min(count, full_count) + EXCESS_VALUE * max(0, count-full_count))/count if count else 1.


class DiscountValues(dict):
    def __init__(self, env, values, full_count=None):
        super().__init__()
        self.values = values
        count = sum(u.type == UNIT and not u.phantom for card in env.state.board[1:]
                    if card is not None for u in card.units)
        if env.state.hero in ('干扰者','王虫'):
            count += sum(u.type == UNIT and not u.phantom for u in env.state.temporary_units)
        if full_count is None:
            full_count = getattr(env, 'live_reward_parameters', {}).get('hyperion_full_count', FULL_COUNT)
        self.kept = factor(count, full_count)

    def __missing__(self, kind):
        value = self[kind] = self.values[kind] * (self.kept if kind == UNIT else 1.)
        return value
