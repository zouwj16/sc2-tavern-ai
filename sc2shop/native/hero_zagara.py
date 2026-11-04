"""Map hero 49 / policy hero 64: passive round-start 生生不息."""
from .mechanics import live_slots, remove_card


def card_value(env, slot):
    # Galaxy truncates EACH real unit value, then adds truncated sacrifice value.
    return (sum(int(env.rules.unit_value(u.type)) for u in env.state.board[slot].units if not u.phantom)
            + int(env.state.positions['gv_献祭卡牌额外资源'][slot]))


def round_start(env):
    if env.state.hero != '扎加拉' or len(live_slots(env)) < 6:
        return
    # Strict comparisons in the map retain the leftmost slot on ties. The
    # second search runs after the first removal and its lost-card effects.
    remove_card(env, max(live_slots(env), key=lambda s: card_value(env, s)))
    remove_card(env, min(live_slots(env), key=lambda s: card_value(env, s)))
    env.change_minerals(12)
