"""One 100-shield application; spatial coverage is a user-selected proxy."""
from .scoring import context_for
from .shield_melee import shield_bonus as combined_bonus


def coverage(env):
    return context_for(env).zeratul_coverage()


def shield_bonus(env, card):
    return combined_bonus(env, card)
