"""Shared unit predicates and card-level plane resolution.

Static maps cover every catalog type and raise KeyError for an unknown type.
Effective ground/air also accounts for the card's lift upgrade. Selecting units
preserves input order, duplicates and object identity. No RNG or mutation.
"""
from functools import cached_property
from types import MappingProxyType


# 力大砖飞 (upgrade definition 5) uses buff enum 13. The map's
# gf_属于巨像单位 keeps these ground units on the ground.
LIFT_UPGRADE_BUFF = 13
LIFT_EXEMPT = frozenset((
    'Colossus', 'Colossus2', 'ColossusTaldarim', 'ColossusTaldarim2',
    'ColossusPurifier', 'ColossusPurifier2', 'ColossusShadow',
    'HybridGeneral', 'VoidSliverDeathGripCrystalAC',
))


def selected(units, allowed, *, include_phantoms):
    return (unit for unit in units
            if (include_phantoms or not unit.phantom) and allowed[unit.type])


class UnitFilters:
    def __init__(self, rules):
        self.rules = rules

    def _map(self, predicate):
        return MappingProxyType({kind: bool(predicate(kind)) for kind in self.rules.units})

    @cached_property
    def biological(self):
        return self._map(lambda k: self.rules.units[k]['attributes']['Biological'])

    @cached_property
    def mechanical(self):
        return self._map(lambda k: self.rules.units[k]['attributes']['Mechanical'])

    @cached_property
    def heroic(self):
        return self._map(lambda k: self.rules.units[k]['attributes']['Heroic'])

    @cached_property
    def nonspecial(self):
        return self._map(lambda k: not self.rules.economy['units'][k]['special'])

    @cached_property
    def biological_nonspecial(self):
        return self._map(lambda k: self.nonspecial[k] and self.biological[k])

    @cached_property
    def mechanical_nonspecial(self):
        return self._map(lambda k: self.nonspecial[k] and self.mechanical[k])

    @cached_property
    def nonhero_nonspecial(self):
        return self._map(lambda k: self.nonspecial[k] and not self.heroic[k])

    @cached_property
    def biological_nonhero_nonspecial(self):
        return self._map(lambda k: self.biological_nonspecial[k] and not self.heroic[k])

    @cached_property
    def infestor_hatchable(self):
        # Biological heroes remain eligible; only the mechanical extension
        # excludes heroes. Special-unit status is deliberately not tested.
        return self._map(lambda k: self.biological[k] or self.mechanical[k] and not self.heroic[k])

    @cached_property
    def ground(self):
        from .hero_combat import metadata
        planes = metadata()['planes']
        return self._map(lambda k: planes[k]['ground'])

    @cached_property
    def air(self):
        from .hero_combat import metadata
        planes = metadata()['planes']
        return self._map(lambda k: planes[k]['air'])

    @cached_property
    def ranged(self):
        from .hero24_rewards import metadata
        units = metadata()
        return self._map(lambda k: units[k]['ranged'])

    @cached_property
    def range_buff_tables(self):
        from .range_buffs import compile_tables
        return compile_tables(self.rules)

    @cached_property
    def combat_buff_masks(self):
        from .buff_concentration import unit_masks
        return MappingProxyType(unit_masks(self.rules))

    @cached_property
    def sunshine_units(self):
        """Immutable catalog inputs; dynamic health stays inside a score read."""
        from .hero24_rewards import metadata
        from .kerrigan_power import FORMS
        info = metadata()
        return MappingProxyType({kind: (
            data['life_max'], int(data['shields_max']), not self.ranged[kind],
            self.ground[kind], kind in LIFT_EXEMPT, kind in FORMS,
            not self.rules.units[kind]['attributes']['Structure'],
            info[kind]['zeratul_shield_target'])
            for kind, data in self.rules.economy['units'].items()
            if data['life_max'] is not None and data['shields_max'] is not None})

    @cached_property
    def sunshine_roach_vitals(self):
        return MappingProxyType({kind: (
            min(500000, max(1, int(data['life_max'] + 0.)*14//10)),
            min(500000, max(1, int(data['shields_max'])*14//10)) if int(data['shields_max']) > 0 else 0)
            for kind, data in self.rules.economy['units'].items()
            if data['life_max'] is not None and data['shields_max'] is not None})

    @cached_property
    def sunshine_roach_coefficients(self):
        from .sunshine import coefficient
        return MappingProxyType({kind: coefficient(life+shields)
                                 for kind, (life, shields) in self.sunshine_roach_vitals.items()})

    @cached_property
    def sunshine_base_coefficients(self):
        from .sunshine import coefficient
        return MappingProxyType({kind: coefficient(min(500000,max(1,int(data['life_max'])))
                                                  + min(500000,max(0,int(data['shields_max']))))
            for kind,data in self.rules.economy['units'].items()
            if data['life_max'] is not None and data['shields_max'] is not None})

    def lifted(self, upgrades):
        """Whether this card's 力大砖飞 lifts its non-colossus ground units."""
        return any(self.rules.upgrades[str(value)]['lv_升级BUFF'] == LIFT_UPGRADE_BUFF
                   for value in upgrades)

    def effective_ground(self, unit_type, *, lifted):
        """Ground plane after the card's lift upgrade; air stays air."""
        return self.ground[unit_type] and not (lifted and unit_type not in LIFT_EXEMPT)

    @cached_property
    def ground_nonspecial(self):
        return self._map(lambda k: self.nonspecial[k] and self.ground[k])

    @cached_property
    def air_only_nonhero_nonspecial(self):
        # Dual-plane units are not air-only.
        return self._map(lambda k: self.nonhero_nonspecial[k] and self.air[k] and not self.ground[k])
