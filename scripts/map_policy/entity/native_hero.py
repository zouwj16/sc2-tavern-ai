"""Read the entity model's hero coordinates, without the legacy available field."""
from ..v4.adapters.heroes import ALIASES,BINDINGS,USED
from sc2shop.native.heroes import IDS,FEATURES
from .heroes63 import BINDINGS as NEW_BINDINGS,ACTIVE_MAP_IDS
import re
from pathlib import Path


def identities(source,symbols,strings):
    inverse={v:k for k,v in symbols.items()};register=inverse['gf_添加一个玩家角色']
    result={}
    for line in source.splitlines():
        if not line.strip().startswith(register+'('):continue
        names=re.findall(r'StringExternal\("([^"]+)"\)',line)
        if not names:continue
        enum=line.strip().split('(',1)[1].split(',',1)[0]
        logical=symbols.get(enum,enum)
        name=next((hero for hero,aliases in ALIASES.items() if logical in aliases),strings.get(names[0],''))
        if name in ACTIVE_MAP_IDS:
            value=re.search(r'const int '+re.escape(enum)+r' = (\d+);',source)
            if not value or int(value[1])!=ACTIVE_MAP_IDS[name]:
                continue
        if name in IDS and logical not in result.setdefault(name,[]):result[name].append(logical)
    if set(result)!=set(IDS):raise ValueError('Missing native hero registration: '+str(set(IDS)-set(result)))
    return result


def emit(fields,hero_enums,offset=238):
    expected=tuple(FEATURES)+('jukebox_restore_round','jukebox_restored','jukebox_picks',
        'jukebox_pick1','jukebox_pick2','jukebox_pick_round1','jukebox_pick_round2')+tuple('aldaris_discount'+str(i) for i in range(1,9))
    count=len(expected)
    if list(fields)!=list(expected) or list(fields.values())!=list(range(count)):
        raise ValueError('Hero observation coordinates changed')
    lines=[f'int[{count}] n5_heroRaw;','int[17] n5_ghostChangedRound;','int N5NativeHeroId (int player) {',
           '    int actualHero=gf_playerToHeroId(player,1);']
    for name,index in IDS.items():
        aliases=hero_enums[name]
        lines.append('    if('+ ' || '.join('actualHero=='+v for v in aliases)+') { return '+str(index)+'; }')
    lines+=['    return 0;','}',Path(__file__).with_name('jukebox.galaxy.in').read_text('utf8'),
            'bool N5ReadNativeHero (int player) {',
            '    int hero=N5NativeHeroId(player);','    int i=0;',
            f'    while(i<{count}) {{ n5_heroRaw[i]=0;n5_features['+str(offset)+'+i]=0;i+=1; }',
            '    if(hero==0) { n4_adapterError="unknown entity hero";return false; }']
    audit=[]
    for name,index in IDS.items():
        values={}
        if name in USED or name in ('母舰核心','先知','航母','执政官','科学球','雷神','医疗运输机','王虫','易爆感染体','破坏者'):
            values['used']='BoolToInt(gv_角色技能已禁用[player][1])'
        values.update(BINDINGS.get(name,{}))
        values.update(NEW_BINDINGS.get(name,{}))
        if name=='德拉肯钻机':
            values['drill_points']='gv_Player_Hero_Var_Int[player][1][ge_角色状态变量德拉肯钻机整数_德拉肯钻机点数]'
        if name=='母舰核心':values['progress']='BoolToInt(gv_母舰核心核心超载[player])'
        if name=='先知':values['progress']='BoolToInt(gv_先知允许放弃升级全额返还气体的次数[player][1])'
        if name=='休伯利安点唱机':
            values.update(jukebox_restore_round='c_n5JukeboxRestoreEstimate',
                jukebox_restored='BoolToInt(gv_休伯利安点唱机复原技能标记!=0)',
                jukebox_picks='n5_jukeboxCount[player]',
                jukebox_pick1='n5_jukeboxPicks[player][0]',jukebox_pick2='n5_jukeboxPicks[player][1]',
                jukebox_pick_round1='n5_jukeboxRounds[player][0]',jukebox_pick_round2='n5_jukeboxRounds[player][1]')
        if name=='阿尔达瑞斯':values.update({f'aldaris_discount{i}':f'BoolToInt(gv_阿尔达瑞斯技能有效[player][{i}])' for i in range(1,9)})
        if not values:continue
        lines.append(f'    if(hero=={index}) {{')
        for key,expr in values.items():
            lines.append(f'        n5_heroRaw[{fields[key]}]={expr};')
            audit.append(dict(hero=name,field=key,index=fields[key],expression=expr))
        lines.append('    }')
    lines += [f'    n5_heroRaw[{fields["stage"]}]=n4_heroStage[player];',
              f'    n5_heroRaw[{fields["source"]}]=n4_heroSource[player];',
              '    if(n4_heroStage[player]==4) { n5_heroRaw[0]=0; }',
              f'    i=0;while(i<{count}) {{ n5_features[{offset}+i]=N5NormalizeInt(n5_heroRaw[i]);i+=1; }}',
              '    return true;','}']
    return '\n'.join(lines)+'\n',audit
