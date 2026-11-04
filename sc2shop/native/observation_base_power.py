"""Portable structured-v2/v4 inputs: raw unit values, without scoring effects."""

PROTOCOL = 'raw-unit-base-power-v1'


def card_base_power(rules, card):
    if card is None:
        return 0.
    return sum(rules.economic_unit_values[unit.type] for unit in card.units
               if unit.type is not None and not unit.phantom)


def observation_base_power(env):
    return sum(card_base_power(env.rules, card) for card in env.state.board[1:])
