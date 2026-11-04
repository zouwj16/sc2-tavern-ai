"""Once per round: select A, then adjacent unlike-race B; A survives fusion."""
FIRST, SECOND = 15, 16


def partners(state, source):
    card = state.board[source]
    if card is None or card.gold:
        return []
    return [slot for slot in (source-1, source+1) if 1 <= slot <= 7
            and state.board[slot] is not None and not state.board[slot].gold
            and state.board[slot].race != card.race]


def targets(env):
    h = env.state.hero_state
    if h['stage'] == SECOND:
        return partners(env.state, h['source'])
    return [slot for slot in range(1, 8) if partners(env.state, slot)]


def select(env, slot):
    h = env.state.hero_state
    if h['stage'] == FIRST:
        h['source'], h['stage'] = slot, SECOND
        return
    from .fusion import combine
    combine(env, slot, h['source'])
    h['used'], h['stage'], h['source'] = 1, 0, 0
