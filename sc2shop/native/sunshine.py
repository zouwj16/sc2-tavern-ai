"""Reward-only Sunshine curve using recoverable max vitals, not power.

Map health percentages add before the final Roach multiplier. Fixed shields
are added before that multiplier; Zeratul retains the existing coverage proxy.
Caches live for one score read. Repeated units share a calculation per kind.
"""
PROTOCOL = 'sunshine-effective-vitals-linear-v1'
POINTS = ((50., 0.), (400., .1), (1000., .2), (3000., .3))


def coefficient(vitals):
    if vitals <= 50.: return 0.
    if vitals < 400.: return (vitals-50.) / 3500.
    if vitals < 1000.: return .1 + (vitals-400.) / 6000.
    if vitals < 3000.: return .2 + (vitals-1000.) / 20000.
    return .3


def layers(stats):
    """Tank has no Potential drain; its Sunshine is entirely independent."""
    enabled, counts = stats.env.attribute_upgrades, stats.upgrade_counts
    sunshine = counts.get(28, 0) if 28 in enabled else 0
    potential = counts.get(27, 0) if 27 in enabled else 0
    paired = min(potential, sunshine) if stats.env.state.hero != '攻城坦克' else 0
    return paired, sunshine-paired


def parameters(stats):
    from .scoring import context_for
    from sc2shop.rl.power_scoring import projection_ratio
    env, card, counts = stats.env, stats.card, stats.upgrade_counts
    context = context_for(env)
    coverage = context.zeratul_coverage()
    if (env.state.hero != '锻炉' and not stats.has_kerrigan
            and not card.custom2 and not card.unit_type3 and not coverage
            and not any(counts.get(u) for u in (6, 7, 12, 13, 19, 30, 39))):
        return None  # immutable base/Roach curves are compiled once per rules object
    # Disabling a reward coefficient does not remove the actual health effect.
    percent = (100. + 40.*counts.get(13, 0) + 20.*counts.get(30, 0)
               + 30.*counts.get(39, 0) + 2.*min(max(card.custom2, 0), 8))
    if env.state.hero != '攻城坦克': percent -= 20.*counts.get(12, 0)
    if counts.get(6): percent += 10.*(1+context.golden_count())*counts[6]
    result = dict(percent=percent, tactical=20. if counts.get(7) else 0.,
                forge=.5*env.state.hero_state['forge_points'] if env.state.hero == '锻炉' else 0.,
                projection=int(projection_ratio(env, card)*100.+.5),
                final=14 if env.state.hero == '蟑螂' else 10,
                charge=5.*stats.energy_strength if counts.get(19) else 0.,
                coverage=coverage)
    # Share identical transforms across cards only during this score read.
    # Never retain the context on CardStats (that would form a GC cycle).
    signature = (*result.values(), stats.lifted, stats.sacrifice_health)
    result['vitals'] = context.cache.setdefault('sunshine_vitals', {}).setdefault(signature, {})
    return result


def max_vitals(stats, kind):
    """Map-style integer max life/shields, without reward health soft caps."""
    env, p = stats.env, stats.sunshine_parameters
    if p is None:
        if env.state.hero == '蟑螂':
            return env.rules.unit_filters.sunshine_roach_vitals[kind]
        data = env.rules.economy['units'][kind]
        return min(500000,max(1,int(data['life_max']))), min(500000,max(0,int(data['shields_max'])))
    cached = p['vitals'].get(kind)
    if cached is not None:
        return cached
    base_life, shields, melee, ground, exempt, queen, nonstructure, target = env.rules.unit_filters.sunshine_units[kind]
    percent = p['percent']
    if melee: percent += p['tactical']
    if ground: percent += p['forge']
    if not queen: percent += p['projection']
    percent = int(percent)
    life = int(base_life + (stats.sacrifice_health if queen else 0.))
    extra = 100.*p['coverage']*target
    if nonstructure: extra += p['charge']
    life = min(500000, max(1, (life*percent//100)*p['final']//10))
    shields = (min(500000, max(1, (shields*percent//100+int(extra))*p['final']//10))
               if shields > 0 or extra > 0 else 0)
    result = p['vitals'][kind] = life, shields
    return result


def weighted_coefficient(stats):
    from .kerrigan_power import FORMS, unit_power
    grouped = stats.unit_counts
    filters = stats.env.rules.unit_filters
    fixed = ((filters.sunshine_roach_coefficients if stats.env.state.hero == '蟑螂'
              else filters.sunshine_base_coefficients) if stats.sunshine_parameters is None else None)
    if len(grouped) == 1:
        kind = next(iter(grouped))
        if kind is None or stats.unit_values[kind] <= 0.: return 0.
        if fixed is not None: return fixed[kind]
        life, shields = max_vitals(stats, kind)
        return coefficient(life+shields)
    weighted = total = 0.
    for kind, count in grouped.items():
        if kind is None: continue
        value = stats.unit_values[kind]
        if value <= 0.: continue
        if kind in FORMS:
            life = stats.env.rules.economy['units'][kind]['life_max']+stats.sacrifice_health
            value = unit_power(stats.env, kind, life, unit_values=stats.unit_values, card=stats.card)
        weight = value*count
        total += weight
        if fixed is not None:
            weighted += weight*fixed[kind]
        else:
            life, shields = max_vitals(stats, kind)
            weighted += weight*coefficient(life+shields)
    return weighted/total if total else 0.


def bonus(stats):
    paired, independent = layers(stats)
    return .25*paired + independent*stats.sunshine_coefficient if independent else .25*paired


def effective_layers(stats):
    paired, independent = layers(stats)
    return paired + (independent if independent and stats.sunshine_coefficient > 0. else 0)
