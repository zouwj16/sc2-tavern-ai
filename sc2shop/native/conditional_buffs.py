"""Edition-cached card-race tables and unit range-conditioned airdrop values."""
from collections import OrderedDict
from functools import lru_cache
import json
from pathlib import Path

_TABLES=OrderedDict()


def card_tables(env,public):
    document=getattr(env,'live_rules_active',{})
    key=(env.rules.fingerprint,document.get('revision'),public,env.state.hero=='攻城坦克')
    if key not in _TABLES:
        from .buff_rewards import compile_coefficients
        values=document.get('permanent_buff_coefficients' if public else 'buff_coefficients',{})
        _TABLES[key]=tuple((table,{k:v for k,v in table.items() if k not in ('14','18','31')})
            for table in (compile_coefficients(values,env.rules,race,env.state.hero) for race in range(4)))
        while len(_TABLES)>64:_TABLES.popitem(last=False)
    return _TABLES[key]


@lru_cache(maxsize=1)
def weapon_ranges():
    return json.loads((Path(__file__).parent/'data/weapon-ranges.json').read_text('utf8'))['units']


def effective_range(stats,kind):
    from .range_buffs import added_range
    return weapon_ranges()[kind]+added_range(stats.env,stats.card,kind,stats.upgrade_counts)


def airdrop(stats,table,parameters):
    if not stats.upgrade_counts.get(2) or 2 not in stats.env.attribute_upgrades:return table
    default,units=table['2']
    threshold=parameters.get('nova_airdrop_range_threshold',5.)
    short=parameters.get('nova_airdrop_short_coefficient',default)
    long=parameters.get('nova_airdrop_long_coefficient',-.1)
    values={kind:units.get(kind,long if effective_range(stats,kind)>threshold else short)
            for kind in stats.unit_counts if kind is not None}
    return dict(table,**{'2':(default,values)})
