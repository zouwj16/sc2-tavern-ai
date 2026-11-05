"""Training episode length and conversion of earlier reward schedules."""
from math import isfinite

TRAINING_ROUNDS = 16


def final_round_value(rounds):
    """Read the terminal round from current or historical evaluation metrics."""
    turn = max(map(int, rounds))
    return rounds[turn] if turn in rounds else rounds[str(turn)]


def spread_last_two(weights):
    """Preserve earlier rounds and divide the previous last two across three."""
    share = (weights[-2] + weights[-1]) / 3
    return [*weights[:-2], share, share, share]


def score_weights(values):
    """Accept a pinned 15-round schedule or an explicit current schedule."""
    weights = list(values)
    if len(weights) not in (TRAINING_ROUNDS - 1, TRAINING_ROUNDS):
        raise ValueError("Expected weights for 15 or 16 rounds")
    if any(not isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Round weights must be finite, nonnegative and have positive total")
    return spread_last_two(weights) if len(weights) < TRAINING_ROUNDS else weights
