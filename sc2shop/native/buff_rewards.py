"""Data-only additive buff coefficients, resolved when a rule edition activates."""
from collections.abc import Mapping
from types import MappingProxyType
from .range_buffs import DEFAULTS as RANGE_DEFAULTS, UPGRADES as RANGE_UPGRADES

FLAT_DEFAULTS={k:.1 for k in (2,3,12,13,18,23,24,29,30,32,33,34,35)}
FLAT_DEFAULTS.update({k:.2 for k in (4,8,9)})
FLAT_DEFAULTS.update({10:.15,16:.15,17:.125,21:.15,39:.15})
FLAT_DEFAULTS[34] = .05
DEFAULTS = {**FLAT_DEFAULTS, 14:.075, 31:.15, **RANGE_DEFAULTS}
POISON_RACE_DEFAULTS = {0:.06, 1:.15, 2:.08, 3:.1}


def normalize(values,rules):
    result={}
    for key,spec in values.items():
        if key not in {str(k) for k in DEFAULTS}:
            raise ValueError('Buff has no adjustable reward coefficient: '+str(key))
        if not isinstance(spec,Mapping) or set(spec)-{'default','units','races'}:
            raise ValueError('Buff coefficient uses default, units and races')
        from .live_rules import _number
        row={}
        def number(value):
            _number(value if value>=0 else -value,1e6)
            if value<0 and key!='2':raise ValueError('Negative coefficient is supported for airdrop')
            return value
        if 'default' in spec:row['default']=number(spec['default'])
        if 'races' in spec:
            from .live_rules import CARD_RACES
            if set(spec['races'])-set(CARD_RACES):raise ValueError('Unknown card race')
            row['races']={race:number(value) for race,value in spec['races'].items()}
        if 'units' in spec:
            row['units']={}
            for kind,value in spec['units'].items():
                if kind not in rules.reward_unit_values:raise ValueError('Unknown unit ID: '+kind)
                row['units'][kind]=number(value)
        result[key]=row
    return result


def merge(base,patch):
    result={key:dict(value,units=dict(value.get('units',{}))) for key,value in base.items()}
    for key,spec in patch.items():
        previous=result.get(key,{})
        result[key]={**previous,**spec,'units':{**previous.get('units',{}),**spec.get('units',{})}}
        if 'races' in previous or 'races' in spec:
            result[key]['races']={**previous.get('races',{}),**spec.get('races',{})}
    return result


def compile_coefficients(values,rules,card_race=None,hero=''):
    from .void_crystal import COEFFICIENTS
    compiled={}
    from .live_rules import CARD_RACES
    race=next((name for name,code in CARD_RACES.items() if code==card_race),None)
    range_tables = rules.unit_filters.range_buff_tables[hero == '攻城坦克']
    for key in dict.fromkeys((*values,'2','31','32',*range_tables)):
        patch=values.get(key,{})
        native=POISON_RACE_DEFAULTS.get(card_race, DEFAULTS[31]) if key=='31' else DEFAULTS[int(key)]
        default=patch.get('races',{}).get(race,patch.get('default',native))
        units=dict(COEFFICIENTS) if key=='18' else {}
        if key in range_tables:
            reference, coefficients = range_tables[key]
            overrides=patch.get('units',{})
            units=(coefficients if default==reference and not overrides else
                   {kind:coefficient*overrides.get(kind,default)/reference
                    for kind,coefficient in coefficients.items()})
        if key=='32':units.update({kind:.15 for kind in ('Tempest','Tempest2','TempestPurifier')})
        if key=='10':units.update({k:.5*default for k in rules.units if not rules.unit_filters.biological[k]})
        if key not in range_tables:units.update(patch.get('units',{}))
        compiled[key]=(default,units if isinstance(units,MappingProxyType) else MappingProxyType(units))
    return MappingProxyType(compiled)


def weighted(stats,default,units,sacrifice=0):
    base=stats.base(sacrifice)
    if not base:return 0.
    counts=stats.unit_counts
    if units.keys().isdisjoint(counts):return default*base
    if stats.has_kerrigan:
        from .kerrigan_power import FORMS,unit_power
        if any(kind in units for kind in FORMS if kind in counts):
            return sum(n*(unit_power(stats.env,kind,
                stats.env.rules.economy['units'][kind]['life_max']+stats.sacrifice_health,
                unit_values=stats.unit_values, card=stats.card) if kind in FORMS else stats.unit_values[kind])
                *units.get(kind,default) for kind,n in counts.items() if kind is not None)
    value=sum(n*stats.unit_values[k]*units.get(k,default) for k,n in counts.items() if k is not None)
    if stats.has_kerrigan:
        ordinary=sum(n*stats.unit_values[k] for k,n in counts.items() if k is not None)
        value+=default*(base-ordinary)
    elif sacrifice:
        raw=sum(n*stats.raw_unit_values[k] for k,n in counts.items() if k is not None)
        if raw:value*=1.+int(sacrifice)/raw
    return value


def adjustment(stats,sacrifice=0):
    """Score compound parts once and replace explicitly overridden flat terms."""
    result=0.
    ranges=[]
    for key,(default,units) in stats.flat_buff_coefficients.items():
        upgrade=int(key)
        if upgrade==18 or upgrade not in stats.env.attribute_upgrades:continue
        count=stats.upgrade_counts.get(upgrade,0)
        if not count:continue
        if stats.env.rules.upgrades[key]['lv_不可叠加']:count=1
        if upgrade in RANGE_UPGRADES:
            ranges.append((count,default,units))
            continue
        old=stats.base(sacrifice)*native_coefficient(stats,upgrade)
        if upgrade==10 and stats.env.power_scoring_v7:old-=.075*stats.nonbiological_base(sacrifice)
        result+=count*(weighted(stats,default,units,sacrifice)-old)
    if ranges:
        if len(ranges)==1:
            count,default,units=ranges[0]
            result+=count*weighted(stats,default,units,sacrifice)
        else:
            # Reuse the same compound sum across cards within this scoring read.
            # The cache contains coefficients only, never state-dependent power.
            key=tuple((count,id(values)) for count,_,values in ranges)
            units=stats.range_coefficients.setdefault(key,{})
            for kind in stats.unit_counts:
                if kind is not None and kind not in units:
                    units[kind]=sum(count*values[kind] for count,_,values in ranges)
            if not stats.has_kerrigan and not sacrifice:
                result+=sum(n*stats.unit_values[kind]*units[kind]
                            for kind,n in stats.unit_counts.items() if kind is not None)
            else:
                default=sum(count*value for count,value,_ in ranges)
                result+=weighted(stats,default,units,sacrifice)
    return result


def native_coefficient(stats,upgrade,kind=None):
    if upgrade in RANGE_UPGRADES:return 0.  # Shared table is the sole scoring path.
    if upgrade==34:return .05
    if stats.env.state.hero=='攻城坦克':
        if upgrade in (12,13):return .2
    if not stats.env.power_scoring_v7:return .1
    if upgrade==10 and kind is not None and not stats.env.rules.unit_filters.biological[kind]:return .075
    return FLAT_DEFAULTS[upgrade]


def unit_adjustment(stats,kind):
    result=0.
    for key,(default,units) in stats.flat_buff_coefficients.items():
        upgrade=int(key)
        if upgrade==18 or upgrade not in stats.env.attribute_upgrades:continue
        count=stats.upgrade_counts.get(upgrade,0)
        if stats.env.rules.upgrades[key]['lv_不可叠加']:count=min(1,count)
        result+=count*(units.get(kind,default)-native_coefficient(stats,upgrade,kind))
    return result
