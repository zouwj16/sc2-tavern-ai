"""Card groups whose real units participate in this round's combat."""
from .state import Card


def combat_cards(env):
    for slot, card in enumerate(env.state.board[1:], 1):
        if card is not None:
            yield slot, card
    if env.state.hero in ('干扰者', '王虫') and env.state.temporary_units:
        yield 0, Card(0, '临时援军', 0, 3, 5, 0, env.state.temporary_units, [], '')
