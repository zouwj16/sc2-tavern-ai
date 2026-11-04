"""One card-level reward multiplier for effective, attached combat upgrades."""

EXCLUDED = frozenset((1, 15, 25, 26, 38))
BONUSES = (0., 0., .02, .04, .08, .16, .32)
PROTOCOL = 'effective-combat-buffs-v3'
COMBAT = frozenset(range(1, 41)) - EXCLUDED
WEAPON_ONLY = frozenset((11, 14, 17, 18, 21, 27, 31, 32, 33, 34, 40))
DAMAGE_MASK = sum(1 << u for u in (17, 21, 27, 33, 40))
REFLECT_POISON = (1 << 4) | (1 << 31)


def unit_masks(rules):
    """Compile static applicability once per rules object, never per score."""
    from .shield_melee import metadata
    from .void_crystal import INEFFECTIVE
    filters, melee = rules.unit_filters, metadata()
    common = sum(1 << u for u in COMBAT)
    weapons = sum(1 << u for u in WEAPON_ONLY)
    result = {}
    for kind, unit in rules.units.items():
        ranged = filters.ranged[kind]
        mask = common
        if not ranged and not melee[kind]['melee']:
            mask &= ~weapons
        if not filters.biological[kind]:
            mask &= ~(1 << 23)
        if not (filters.biological[kind] and ranged):
            mask &= ~(1 << 22)
        if kind in INEFFECTIVE:
            mask &= ~(1 << 18)
        if unit['attributes']['Structure']:
            mask &= ~(1 << 19)
        if not (filters.ground[kind] or filters.air[kind] and ranged):
            mask &= ~(1 << 5)
        result[kind] = mask
    return result


def multiplier(stats):
    """One static applicability pass; shared CardStats caches the result."""
    env, counts = stats.env, stats.upgrade_counts
    candidates = {u: n for u, n in counts.items()
                  if u in COMBAT and u in env.attribute_upgrades}
    if sum(candidates.values()) < 2:
        return 1.
    required = sum(1 << u for u in candidates)
    applicable = 0
    masks = env.rules.unit_filters.combat_buff_masks
    for unit in stats.real_units:
        if unit.type is not None and stats.unit_values[unit.type] > 0:
            applicable |= masks[unit.type]
            if applicable & required == required:
                break
    if not applicable:
        return 1.
    if stats.buff_coefficients:
        from .void_crystal import INEFFECTIVE
        range_tables=env.rules.unit_filters.range_buff_tables[env.state.hero=='攻城坦克']
        for key,(default,units) in stats.buff_coefficients.items():
            upgrade=int(key)
            if upgrade not in candidates:continue
            # Static applicability is already present in the unit masks.
            if key in range_tables and units is range_tables[key][1]:continue
            bit=1<<upgrade
            enabled=any(u.type is not None and stats.unit_values[u.type]>0 and units.get(u.type,default)>0
                        and (masks[u.type]&bit or upgrade==18 and u.type in INEFFECTIVE)
                        for u in stats.real_units)
            applicable=(applicable|bit) if enabled else (applicable&~bit)
    # Existing reflect/poison synergy supplies a damage source without a weapon.
    if required & REFLECT_POISON == REFLECT_POISON and applicable & (1 << 4):
        applicable |= (1 << 31) | (required & DAMAGE_MASK)
    if applicable & required & (1 << 14):
        real_addon = any(stats.addon_kinds)
        if real_addon and len(stats.real_units) != len(stats.card.units):
            real_addon = any(u.type in ('Reactor', 'TechLab', 'TechReactor') for u in stats.real_units)
        if not real_addon or not stats.addon_bonus:
            applicable &= ~(1 << 14)
    if applicable & required & (1 << 19) and not stats.energy_strength:
        applicable &= ~(1 << 19)
    if applicable & required & (1 << 37) and not stats.card.unit_type3:
        applicable &= ~(1 << 37)
    if applicable & required & (1 << 34) and 4 not in candidates:
        from .shield_melee import metadata
        data = metadata()
        if not any(u.type is not None and masks[u.type] and data[u.type]['anti_air'] for u in stats.real_units):
            applicable &= ~(1 << 34)
    if 28 in candidates:
        from .sunshine import effective_layers
        candidates[28] = effective_layers(stats)
    nonstacking = env.rules.nonstacking_upgrades
    n = sum(1 if u in nonstacking else count
            for u, count in candidates.items() if applicable & (1 << u))
    return 1. + BONUSES[min(n, 6)]
