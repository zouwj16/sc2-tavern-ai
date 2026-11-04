"""Policy-only skill gates; native human-player hero rules stay in Triggers."""
from scripts.map_policy.v4.adapters.source import function_body


def install(source):
    tier='gv_e78EA9E5AEB6E79A84E98592E9A686E7AD89E7BAA7[player]'
    gate=f'    if(hero==40 && {tier}<2) {{ return false; }}'
    for name in ('N4HeroAvailable','N5HeroAvailable'):
        start,end,body=function_body(source,name)
        if gate in body:continue
        marker='    int slot;' if name=='N4HeroAvailable' else '    int slot=1;'
        # The legacy function has further declarations; insert after its last one.
        if name=='N4HeroAvailable':marker='    bool reserve=false;'
        if body.count(marker)!=1:raise ValueError('Skill gate boundary changed: '+name)
        source=source[:start]+body.replace(marker,marker+'\n'+gate,1)+source[end:]
    return source
