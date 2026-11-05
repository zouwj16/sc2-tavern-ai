"""Versioned training constraints; these do not change native game mechanics."""
from sc2shop.rounds import TRAINING_ROUNDS
from ..native.state import Action


def mineral_reserve(env):
    """Conservative budget for known end-of-round mineral-dependent effects.

    Read attached rules, including copied rules, rather than only card identity.
    New Folsom consumes one per resolved branch; other guards require minerals
    to remain afterward. Yagdra egg quality grows with minerals, capped at six.
    The accepted training environment has no player heroes (including Adjutant).
    """
    consumers = threshold = 0
    for card in env.state.board:
        if card is None:
            continue
        for rule in card.rules:
            if rule.template in (103, 108):
                threshold = max(threshold, 1)
            if rule.template == 140 and rule.variant:
                consumers += 1
        if any(unit.type == 'YagdraEggBig' and not unit.phantom for unit in card.units):
            threshold = max(threshold, 6)
    return consumers + threshold


def constrain(env, legal):
    """Called after pending-choice and emergency turn-budget guards."""
    p = env.state.player
    if env.state.round == 1 and not any(env.state.board):
        plays = [a for a in legal if a.kind == 'play']
        buys = [a for a in legal if a.kind == 'buy']
        indices = {a.index for a in buys}
        opening = plays or buys + [a for a in legal if a.kind == 'reserve' and a.index in indices]
        if opening:
            return opening
    # Locking becomes a deliberate commitment to finish. No hidden action is
    # substituted: PPO observes and executes the explicit end_turn transition.
    if p['gv_陈列商品被锁定']:
        return [Action('end_turn')]
    result = list(legal)
    if not any(env.state.shop[1:9]) or env.state.round == TRAINING_ROUNDS:
        result = [a for a in result if a.kind != 'freeze']
    if env.state.round < TRAINING_ROUNDS and Action('refresh') in result:
        money = p['gv_玩家的晶体矿数']
        price = p['gv_玩家主动刷新陈列商品需要晶体矿数']
        cost = 0 if p['gv_玩家免费刷新次数'] > 0 else price
        reserve = mineral_reserve(env)
        affordable_surplus = money > reserve and money - cost >= reserve
        expires = p['gv_玩家免费刷新次数之中仅限本回合的部分'] > 0
        if affordable_surplus or expires:
            result = [a for a in result if a.kind != 'end_turn']
    assert result and all(a in legal for a in result)
    return result
