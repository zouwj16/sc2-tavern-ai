"""Only refresh is blocked until any good is purchased."""
from ..native.state import Action


def constrain(env, legal):
    if not env.committed_shop_ids:
        return legal
    result = [a for a in legal if a.kind != 'refresh']
    # The resource-spending hygiene rule must not force a purchase merely
    # because a refresh is affordable while retained goods block that refresh.
    if Action('end_turn') not in result:
        result.append(Action('end_turn'))
    return result


def observe(env, observation):
    return observation
