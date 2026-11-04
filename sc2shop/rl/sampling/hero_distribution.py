"""Training-only hero shares, using ordinary seeds and unchanged game resets."""
import random

from ...native.heroes import hero_for_seed


def acceptance(pool, probabilities):
    """Specified absolute shares; unspecified heroes share the remainder."""
    if set(probabilities)-set(pool):raise ValueError('Requested hero is outside the training cohort')
    remaining=len(pool)-len(probabilities)
    total=sum(probabilities.values())
    if not remaining and abs(total-1)>1e-12:raise ValueError('Complete hero probabilities must sum to one')
    other=(1-total)/remaining if remaining else 0
    weights={hero:probabilities.get(hero,other) for hero in pool}
    maximum=max(weights.values())
    return {hero:value/maximum for hero,value in weights.items()}


def select_seed(next_seed, stride, mapping, pool, chances):
    # Reject seeds before constructing a game. Hero selection and acceptance use
    # independent streams; economy RNG and saved in-flight games are untouched.
    while True:
        selected=mapping(next_seed)
        next_seed+=stride
        hero=hero_for_seed(selected,pool)
        if random.Random(selected ^ 0x53414D504C45).random()<chances[hero]:
            return selected,next_seed
