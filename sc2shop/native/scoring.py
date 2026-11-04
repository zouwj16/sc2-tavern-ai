"""Read-scoped scoring statistics and an explicit unit-value table.

Contexts never survive a score call. Ordered unit sums and each formula's
original arithmetic order are retained; counts do not replace weighted sums.
"""
from contextlib import contextmanager
from functools import cached_property


# 挂件连携 (upgrade definition 14): matching Reactor or TechLab/TechReactor
# cards grant 15% attack speed per upgrade card, capped at two stacks.
ADDON_SYNERGY_UPGRADE = 14
ADDON_SYNERGY_COEFFICIENT = .075
ADDON_SYNERGY_MAX_STACKS = 2
ADDON_REACTOR_UNITS = frozenset(('Reactor',))
ADDON_TECH_UNITS = frozenset(('TechLab', 'TechReactor'))


def _addon_kinds(card):
    kinds = {unit.type for unit in card.units}
    return (bool(kinds & ADDON_REACTOR_UNITS), bool(kinds & ADDON_TECH_UNITS))


class CardStats:
    def __init__(self, context, card):
        from .kerrigan_power import FORMS
        # Do not retain the parent context: context.cards -> stats -> context
        # would keep whole-board unit tuples alive until cyclic GC runs.
        self.env, self.unit_values, self.card = context.env, context.unit_values, card
        self.raw_unit_values = context.raw_unit_values
        self.range_coefficients = context.range_coefficients
        template=self.env.rules.templates.get(card.template_id)
        race=template.race if template is not None else card.race
        self.buff_coefficients,self.flat_buff_coefficients = context.card_buff_tables[race]
        self.real_units = tuple(u for u in card.units if not u.phantom)
        self.upgrade_counts = {}
        for upgrade in card.upgrades:
            self.upgrade_counts[upgrade] = self.upgrade_counts.get(upgrade, 0) + 1
        if self.upgrade_counts.get(2):
            from .conditional_buffs import airdrop
            self.buff_coefficients=airdrop(self,self.buff_coefficients,context.reward_parameters)
            self.flat_buff_coefficients={k:v for k,v in self.buff_coefficients.items() if k not in ('14','18','31')}
        self.flat_buff_coefficients = ({k:v for k,v in self.flat_buff_coefficients.items()
                                       if self.upgrade_counts.get(int(k)) and int(k) in self.env.attribute_upgrades}
                                      if self.upgrade_counts else {})
        sunshine = self.upgrade_counts.get(28, 0) if 28 in self.env.attribute_upgrades else 0
        # Sunshine already needs a type histogram. Reuse it for the Kerrigan
        # predicate instead of adding another full unit traversal.
        if sunshine:
            potential = (self.upgrade_counts.get(27, 0) if 27 in self.env.attribute_upgrades
                         and self.env.state.hero != '攻城坦克' else 0)
            self.has_kerrigan = (not FORMS.isdisjoint(self.unit_counts) if sunshine > potential
                                 else any(u.type in FORMS for u in self.real_units))
        else:
            self.has_kerrigan = any(u.type in FORMS for u in self.real_units)
        self.bases = {}
        self.nonbiological_bases = {}

    @cached_property
    def unit_counts(self):
        from collections import Counter
        from operator import attrgetter
        return Counter(map(attrgetter('type'), self.real_units))

    @cached_property
    def concentration_multiplier(self):
        from .buff_concentration import multiplier
        return multiplier(self)

    @cached_property
    def sunshine_parameters(self):
        from .sunshine import parameters
        return parameters(self)

    @cached_property
    def sunshine_coefficient(self):
        from .sunshine import weighted_coefficient
        return weighted_coefficient(self)

    @cached_property
    def energy_strength(self):
        return context_for(self.env).energy_strength(self.slot) if self.slot else 0.

    @cached_property
    def slot(self):
        return next((i for i, c in enumerate(self.env.state.board) if c is self.card), None)

    @cached_property
    def addon_bonus(self):
        if ADDON_SYNERGY_UPGRADE not in getattr(self.env, 'attribute_upgrades', ()):
            return 0.
        counts = context_for(self.env).addon_counts
        if not counts[0] and not counts[1]:
            return 0.
        reactor, tech = self.addon_kinds
        stacks = min(ADDON_SYNERGY_MAX_STACKS,
                     (counts[0] if reactor else 0) + (counts[1] if tech else 0))
        if stacks and '14' in self.buff_coefficients:
            default, units = self.buff_coefficients['14']
            if not units:
                return default * stacks
            from .buff_rewards import weighted
            base = self.base()
            return stacks * weighted(self, default, units) / base if base else 0.
        return ADDON_SYNERGY_COEFFICIENT * stacks

    @cached_property
    def addon_kinds(self):
        return _addon_kinds(self.card)

    @cached_property
    def lifted(self):
        return self.env.rules.unit_filters.lifted(self.card.upgrades)

    def effective_ground(self, unit_type):
        return self.env.rules.unit_filters.effective_ground(
            unit_type, lifted=self.lifted)

    @cached_property
    def sacrifice_health(self):
        return self.env.state.positions['gv_献祭生命值'][self.slot] if self.slot is not None else 0.

    def base(self, sacrifice=0):
        if sacrifice not in self.bases:
            env, values = self.env, self.unit_values
            if not self.has_kerrigan:
                value = self.card.power(env.rules, frozenset(), 0, unit_values=values)
                if int(sacrifice):
                    raw_base = sum(self.raw_unit_values[u.type] for u in self.real_units if u.type is not None)
                    value += int(sacrifice)*(value/raw_base if raw_base else 1.)
            else:
                from .kerrigan_power import FORMS, unit_power
                value = 0.
                for unit in self.real_units:
                    if unit.type is None:
                        continue
                    if unit.type in FORMS:
                        life = env.rules.economy['units'][unit.type]['life_max'] + self.sacrifice_health
                        value += unit_power(env, unit.type, life, unit_values=values, card=self.card)
                    else:
                        value += values[unit.type]
            self.bases[sacrifice] = value
        return self.bases[sacrifice]

    def nonbiological_base(self, sacrifice=0):
        """Current reward values, cached only within this score read."""
        if sacrifice not in self.nonbiological_bases:
            from .kerrigan_power import FORMS, unit_power
            biological = self.env.rules.unit_filters.biological
            value = 0.
            for unit in self.real_units:
                kind = unit.type
                if kind is None or biological[kind]:
                    continue
                if kind in FORMS:
                    life = self.env.rules.economy['units'][kind]['life_max'] + self.sacrifice_health
                    value += unit_power(self.env, kind, life, unit_values=self.unit_values, card=self.card)
                else:
                    value += self.unit_values[kind]
            if not self.has_kerrigan and sacrifice:
                raw = sum(self.raw_unit_values[u.type] for u in self.real_units if u.type is not None)
                value += int(sacrifice) * value / raw if raw else 0.
            self.nonbiological_bases[sacrifice] = value
        return self.nonbiological_bases[sacrifice]


class ScoreContext:
    def __init__(self, env, unit_values=None, cache=None):
        self.env = env
        public = unit_values is not None and unit_values is env.public_unit_values
        parameters = getattr(env, 'live_public_reward_parameters' if public else 'live_reward_parameters', {})
        self.buff_coefficients = getattr(env,'live_public_buff_coefficients' if public else 'live_buff_coefficients',{})
        self.flat_buff_coefficients = getattr(env,'live_public_flat_buff_coefficients' if public else 'live_flat_buff_coefficients',{})
        from .conditional_buffs import card_tables
        self.card_buff_tables=card_tables(env,public)
        self.reward_parameters=parameters
        from .crowd_diminishing import KINDS
        self.crowd_kinds=getattr(env,'live_public_crowd_kinds' if public else 'live_crowd_kinds',KINDS)
        self.queen_bonus = parameters.get('kerrigan_queen_bonus', 15000.)
        self.kerrigan_health_soft_cap = parameters.get('kerrigan_health_soft_cap', 0.)
        self.kerrigan_health_excess_coefficient = parameters.get('kerrigan_health_excess_coefficient', 1.)
        from .shield_melee import scene, DiscountValues
        self.scene = scene(env)
        self.raw_unit_values = env.power_unit_values if unit_values is None else unit_values
        self.unit_values = DiscountValues(self.raw_unit_values, self.scene["coefficient"])
        from .hyperion_diminishing import DiscountValues as HyperionValues, FULL_COUNT
        self.unit_values = HyperionValues(env, self.unit_values, parameters.get('hyperion_full_count', FULL_COUNT))
        self.cache = {} if cache is None else cache
        self.cards = {}
        self.range_coefficients = {}

    def card(self, card):
        key = id(card)
        if key not in self.cards:
            self.cards[key] = CardStats(self, card)
        return self.cards[key]

    @cached_property
    def first_queen(self):
        for card in self.env.state.board[1:]:
            if card is not None:
                count = sum(u.type == 'KerriganChar' and not u.phantom for u in card.units)
                if count: return card, count
        return None, 0

    def queen_bonus_for(self, card):
        first, count = self.first_queen
        # Units on a card have identical health/upgrades; share one bonus within
        # that card. Later board slots receive no Queen bonus.
        return self.queen_bonus/count if card is first else 0.

    @cached_property
    def addon_counts(self):
        counts = [0, 0]
        for card in self.env.state.board[1:]:
            if card is None or ADDON_SYNERGY_UPGRADE not in card.upgrades:
                continue
            reactor, tech = self.card(card).addon_kinds
            counts[0] += reactor
            counts[1] += tech
        return tuple(counts)

    def addon_bonus(self, card):
        return self.card(card).addon_bonus

    def golden_count(self):
        if 'golden_count' not in self.cache:
            from .mechanics import golden
            self.cache['golden_count'] = sum(bool(c and c.template_id != 0 and golden(c))
                                              for c in self.env.state.board[1:])
        return self.cache['golden_count']

    def energy_strength(self, slot):
        # Sunshine and shield scoring share this read-only field. Count each
        # source once, rather than scanning every nearby army for every card.
        if 'energy_sources' not in self.cache:
            from .mechanics import aura, golden, live_slots
            energetic = aura(self.env, (126,))
            multiplier = (3 if golden(self.env.state.board[energetic]) else 2) if energetic else 1
            sources = []
            for position in live_slots(self.env):
                stats = self.card(self.env.state.board[position])
                counts = stats.__dict__.get('unit_counts')
                strength = (counts.get('Pylon', 0) + multiplier*counts.get('VoidPylon', 0)
                            if counts is not None else
                            sum(1 if u.type == 'Pylon' else multiplier if u.type == 'VoidPylon' else 0
                                for u in stats.real_units))
                sources.append((position, strength))
            self.cache['energy_sources'] = sources
        radius = self.env.state.player['gv_能量场范围']
        return sum(strength for position, strength in self.cache['energy_sources']
                   if abs(position-slot) <= radius)

    def zeratul_coverage(self):
        if 'zeratul_coverage' not in self.cache:
            count = 0
            for card in self.env.state.board[1:]:
                if card is None:
                    continue
                for unit in self.card(card).real_units:
                    if unit.type == 'ZeratulVoidAiur01':
                        count += 1
                        if count == 3:
                            break
                if count == 3:
                    break
            self.cache['zeratul_coverage'] = min(1., .25 + .25 * count) if count else 0.
        return self.cache['zeratul_coverage']


def context_for(env):
    context = getattr(env, '_score_context', None)
    if isinstance(context, ScoreContext):
        return context
    # Existing direct helper callers may supply a legacy scene-cache dict.
    return ScoreContext(env, cache=context)


@contextmanager
def scoring_scope(env, *, unit_values=None, reuse=False):
    previous = getattr(env, '_score_context', None)
    if reuse and isinstance(previous, ScoreContext) and unit_values is None:
        yield previous
        return
    context = ScoreContext(env, unit_values)
    env._score_context = context
    try:
        yield context
    finally:
        env._score_context = previous


def card_power(env, card, sacrifice=0):
    if not isinstance(getattr(env, '_score_context', None), ScoreContext):
        with scoring_scope(env):
            return card_power(env, card, sacrifice)
    from .crowd_diminishing import card_power as discounted
    value = discounted(env, card, sacrifice)
    if len(card.upgrades) < 2:
        return value
    return value * context_for(env).card(card).concentration_multiplier


def undiscounted_card_power(env,card,sacrifice=0):
    from .poison import bonus as poison_bonus
    from .ascension import bonus as ascension_bonus
    stats = context_for(env).card(card)
    if getattr(env,'power_scoring_v7',False):
        from sc2shop.rl.power_scoring import card_power
        from .hero_combat import bonus
        return card_power(env,card,sacrifice)+bonus(env,card)+poison_bonus(stats,sacrifice)+ascension_bonus(stats,sacrifice)
    from .kerrigan_power import scoring_base
    from .power_buffs import attribute_multiplier
    from .hero_combat import bonus
    return (scoring_base(env, card, sacrifice) * attribute_multiplier(env, card, sacrifice)
            * (1. + context_for(env).addon_bonus(card)) + bonus(env, card)+poison_bonus(stats,sacrifice)+ascension_bonus(stats,sacrifice))
