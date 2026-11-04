"""Current selectable hero identities and read-only native inventory bindings."""
from pathlib import Path
import re
from sc2shop.native.heroes_sixth import NAMES,MAP_IDS

ACTIVE_MAP_IDS=dict(zip(NAMES,MAP_IDS))
ACTIVE_MAP_IDS['扎加拉']=49
BINDINGS={
 '幽灵':dict(ghost_emp='BoolToInt(gv_超级EMP开启[player][1])',ghost_changed_round='n5_ghostChangedRound[player]'),
 '科学球':dict(science_uses='gv_科学球可用技能次数[player][1]',science_count='gv_科学球已记录单位数量[player]'),
 '火蝠':dict(firebat_uses='gv_Player_Hero_Var_Int[player][1][ge_角色状态变量火蝠整数_火蝠技能使用计数]'),
 '易爆感染体':dict(infested_cooldown='gv_感染体主动技能冷却时间[player][1]'),
 '破坏者':dict(ravager_charges='gv_破坏者技能次数[player][1]'),
 '王虫':dict(overlord_entry_spent='BoolToInt(gv_Player_Hero_Var_Int[player][1][ge_HeroVar_Artanis_Int3_Artanis_CardCount]>=1)',
             overlord_sale_spent='BoolToInt(gv_Player_Hero_Var_Int[player][1][ge_HeroVar_Artanis_Int3_Artanis_OperationCount]>=1)'),
 '医疗运输机':dict(medivac_count='gv_医疗机记录数量_存储卡牌[player]'),
 '亚顿之矛':dict(adun_fragments='gv_亚顿之矛太阳能碎片数量[player]',adun_cursor='gv_亚顿之矛兑换内容最大索引[player]%50'),
 '泽拉图':dict(zeratul_race='gv_泽拉图种族类型[player]',zeratul_streak='gv_泽拉图同种族进场计数[player]',
               zeratul_required='gv_泽拉图任务需求数量[player]',
               **{f'zeratul_done{r}':f'gv_泽拉图不同种族任务进度[player][{r}]' for r in range(4)})}


def install(runtime,map_source,symbols,strings,contract,tables):
    from scripts.map_policy.v4.adapters.source import function_body,resolve_identifiers,functions
    from .native_hero import emit,identities
    from .fixture_runtime import replace
    code,audit=emit(tables.hero_fields,identities(map_source,symbols,strings))
    code=resolve_identifiers(code,symbols,map_source+'\n'+runtime+'\n'+code)
    runtime=hero_limits(runtime,contract['heroes'])
    if 'bool N5ReadHeroMemories (int player) {' in runtime:
        if f'fixed[{contract["features"]}] n5_features;' not in runtime or f'int[{contract["templates"]}] n5_templates;' not in runtime:
            raise ValueError('Existing hero runtime has a different observation protocol')
        # Same input columns do not imply the same hero vocabulary. Refresh
        # identity bindings when exporting a new 64-hero actor onto a 63-hero map.
        for name in ('N5NativeHeroId','N5ReadNativeHero'):
            runtime=replace(runtime,name,function_body(code,name)[2])
        return runtime,audit
    for name in ('N5NativeHeroId','N5ReadNativeHero'):
        runtime=replace(runtime,name,function_body(code,name)[2])
    if 'int[17] n5_ghostChangedRound;' not in runtime:runtime='int[17] n5_ghostChangedRound;\n'+runtime
    offer_rows=contract.get('adun_offer_rows',4)
    code=Path(__file__).with_name('heroes63.galaxy.in').read_text('utf8').replace('s<=4','s<='+str(offer_rows))+'\n'+memory_reader(contract['policy_units'],offer_rows)
    code=resolve_identifiers(code,symbols,map_source+'\n'+runtime+'\n'+code)
    prototypes='\n'.join(body.split('{',1)[0].rstrip()+';' for _,_,body in functions(code).values())
    runtime=prototypes+'\n'+runtime+'\n'+code
    from .native_units import emit as unit_reader
    unit_code=unit_reader(tables,{'count_unit_ids':list(map(int,tables.arrays['policy_unit_ids']))})
    runtime=replace(runtime,'N5UnitRegistry',function_body(unit_code,'N5UnitRegistry')[2])
    # Hook policy interfaces only. Human game rules in MapScript/Triggers are
    # read and invoked through their existing native entry points.
    for name,needle,insertion in [
        ('N5HeroTarget','    if(hero==49)', '    if(hero>=50) { return N5Hero6Target(player,hero,slot); }\n'),
        ('N5HeroAvailable','    if(hero==49)', '    if(hero>=50) { return N5Hero6Available(player,hero); }\n'),
        ('N5TryCommit','    if(hero==49 ', '    if(hero>=50 && (action==86 || n4_heroStage[player]>=17 || N5Hero6HasMenu(player))) { return N5Hero6Commit(player,action); }\n'),
        ('N5ReadNativeMenu','    if(!N4ReadChoice(player))', '    if(N5NativeHeroId(player)>=50 && N5Hero6HasMenu(player)) { return N5Hero6ReadMenu(player); }\n'),
    ]:
        start,end,body=function_body(runtime,name)
        if needle not in body:raise ValueError('Hero interface boundary changed: '+name)
        body=body.replace(needle,insertion+needle,1)
        runtime=runtime[:start]+body+runtime[end:]
    start,end,body=function_body(runtime,'N5ReadNativeMenu')
    body=body.replace('if(kind==1) { n5_templates[21+row]=value; }','n5_templates[21+row]=value;')
    runtime=runtime[:start]+body+runtime[end:]
    start,end,body=function_body(runtime,'N5ReadNativeComponents')
    needle='    return N5ReadNativeMenu(player);'
    assert needle in body
    runtime=runtime[:start]+body.replace(needle,'    if(!N5ReadHeroMemories(player)) { return false; }\n'+needle,1)+runtime[end:]
    # The outlaw's evolving missions are already typed by its own counters.
    # Its dynamic text and the science sample must not enter the static card
    # effect parser, nor borrow the last decoded card's roles/guard flags.
    start,end,body=function_body(runtime,'N5ReadNativeBoard')
    inverse={v:k for k,v in symbols.items()}
    index=inverse.get('gv_cards_of_players','gv_cards_of_players')+'[player][slot].'+inverse.get('lv_index','lv_index')
    body=body.replace(index+' < -3',index+' < -3 && '+index+' != -10')
    needle='            if(!N4DecodeCard(player,'
    pos=body.find(needle)
    if pos<0:raise ValueError('Native card decoding boundary changed')
    ending=body.find('            n5_templates[14+row]=model;',pos)
    if ending<0:raise ValueError('Native board identity boundary changed')
    original=body[pos:ending]
    custom='''            if((N5NativeHeroId(player)==52 && model==151) || INDEX==-10) {
                n5_roleCount=0;n4_guard=false;n4_dark=false;behavior=0;
                if(model==151) { behavior=7; }
            } else {
ORIGINAL            }
'''.replace('INDEX',index).replace('ORIGINAL',original)
    runtime=runtime[:start]+body[:pos]+custom+body[ending:]+runtime[end:]
    # Publish new identities at the existing AI registry boundary, without
    # fabricating a measured ranking for these untrained heroes.
    runtime='void N5RegisterHeroes63 ();\n'+runtime+'\n'+hero_registry(contract['heroes'])+'\n'
    start,end,body=function_body(runtime,'N5HeroRegistry')
    runtime=runtime[:start]+body[:-1]+'    N5RegisterHeroes63();\n}'+runtime[end:]
    runtime=relocate(runtime,contract)
    return runtime,audit


def hero_limits(runtime,hero_count):
    """Keep native episode and offered-hero gates aligned with the actor vocabulary."""
    from scripts.map_policy.v4.adapters.source import function_body
    from .fixture_runtime import replace
    from sc2shop.native.heroes import IDS,SUPPORTED_NAMES
    if hero_count not in (63,64):raise ValueError('Unsupported hero vocabulary')
    supported_count=sum(IDS[name]<=hero_count for name in SUPPORTED_NAMES)
    for name,patterns in (
        ('N5ReadNativeEpisode',((r'\bhero>(?:49|63|64)\b','hero>'+str(hero_count)),)),
        ('N4PreferredHero',((r'%(?:49|63|64)\b','%'+str(supported_count)),
                            (r'\bmodel<=(?:49|63|64)\b','model<='+str(hero_count)),
                            (r'\brank<=(?:49|63|64)\b','rank<='+str(hero_count)))),
    ):
        body=function_body(runtime,name)[2]
        for pattern,value in patterns:
            body,count=re.subn(pattern,value,body)
            if count!=1:raise ValueError('Hero vocabulary boundary changed: '+name)
        runtime=replace(runtime,name,body)
    return runtime


def hero_registry(hero_count):
    from sc2shop.native.heroes import IDS
    from sc2shop.native.heroes import SUPPORTED_NAMES
    lines=['void N5RegisterHeroes63 () {']
    for name,id in ACTIVE_MAP_IDS.items():
        model=IDS[name]
        if model>hero_count:continue
        enabled=str(name in SUPPORTED_NAMES).lower()
        lines += [f'    DataTableSetInt(true,"N4/hero/{id}",{model});',f'    DataTableSetBool(true,"N4/enabled/{id}",{enabled});',
                  f'    DataTableSetInt(true,"N4/rank/{id}",{model});']
        if name in SUPPORTED_NAMES:
            lines.append(f'    DataTableSetInt(true,"N4/test-hero/{SUPPORTED_NAMES.index(name)}",{model});')
    return '\n'.join(lines+['}'])


def relocate(runtime,contract):
    """Move only input coordinates, before installing the new folded actor."""
    from scripts.map_policy.v4.adapters.source import functions
    g=contract['global_features'];delta=g-390;p=contract['policy_units'];t=contract['templates']
    # Literal feature coordinates are confined to the input adapters. Model
    # coefficient offsets, native template IDs and game constants stay intact.
    runtime=re.sub(r'n5_features\[(\d+)',lambda m:'n5_features['+str(int(m[1])+delta if int(m[1])>=298 else int(m[1])),runtime)
    runtime=re.sub(r'(?:fixed|int)\[(?:1359|60|59|459)\]\s+n5_(?:features|heroRaw|templates|saved_features|saved_heroRaw|saved_templates|resultFeatures|resultTemplates);',
        lambda m:re.sub(r'\[\d+\]',lambda n:'['+str({'1359':contract['features'],'60':79,'59':t,'459':t}[n[0][1:-1]])+']',m[0],count=1),runtime)
    # Multi-dimensional snapshot/count buffers use these same typed columns.
    runtime=re.sub(r'\[241\](\s+n5_\w+)',lambda m:f'[{p}]'+m[1],runtime)
    runtime=re.sub(r'\[241\](?=\[32\]\s+n5_descriptorWeights)',f'[{p}]',runtime)
    runtime=re.sub(r'\[240\](\s+n5_descriptorUnits)',lambda m:f'[{p-1}]'+m[1],runtime)
    runtime=re.sub(r'\[1359\](\s+n5_resultFeatures)',lambda m:f'[{contract["features"]}]'+m[1],runtime)
    runtime=re.sub(r'\[1687\](\s+n5_resultCounts)',lambda m:f'[{7*p}]'+m[1],runtime)
    runtime=re.sub(r'\[(?:59|459)\](\s+n5_(?:saved_templates|resultTemplates))',lambda m:f'[{t}]'+m[1],runtime)
    for name,(start,end,body) in sorted(functions(runtime).items(),key=lambda r:r[1][0],reverse=True):
        if not name.startswith('N5') or name in ('N5ReadNativeHero','N5ReadHeroMemories','N5RegisterHeroes63'):continue
        if name=='N5ReadNativeEpisode':body=body.replace('hero>49','hero>63')
        if name=='N5ReadNativeGlobalCounts':body=body.replace('count=313;while(count<326)',f'count={313+delta};while(count<{326+delta})')
        for old,new in [(1359,contract['features']),(390,g),(241,p)]:
            body=re.sub(r'(?<=[<>=])'+str(old)+r'\b',str(new),body)
        if name=='N5MenuUnitIndex':body=body.replace('return 241;',f'return {p};')
        if name=='N5ReadNativeUnitCounts':body=body.replace('index>240',f'index>{p-1}')
        if name in ('N5ResultEqual','N5ResultStore'):body=body.replace('row*241',f'row*{p}')
        if name in ('N5SaveDecisionInput','N5SameDecisionInput','N5ResultEqual','N5ResultStore'):
            body=re.sub(r'i<(?:59|459)\b','i<'+str(t),body)
            body=body.replace('i<60', 'i<79')
        if name=='N5TokenKey':
            body=body.replace('i<459','i<'+str(t))
        runtime=runtime[:start]+body+runtime[end:]
    from .fixture_runtime import replace
    from scripts.map_policy.v4.adapters.source import function_body
    body=function_body(runtime,'N4PreferredHero')[2]
    body=body.replace('%49','%63').replace('model<=49','model<=63').replace('rank<=49','rank<=63')
    runtime=replace(runtime,'N4PreferredHero',body)
    return runtime


def memory_reader(unit_count,offer_rows=4):
    """Exactly the integer layout consumed by gpu.hero_memories; no float IDs."""
    return '''bool N5ReadHeroMemories (int player) {
    int i=459;
    int u;
    int id;
    int offer;
    int kind;
    int group;
    int hero=N5NativeHeroId(player);
    while(i<MEMORY_END) { n5_templates[i]=0;i+=1; }
    if(hero==51) {
        i=1;
        while(i<=gv_科学球已记录单位数量[player]) {
            if(gv_科学球已记录单位[player][i]!=null && gv_科学球已记录单位[player][i]!="") {
                u=N5MenuUnitIndex(gv_科学球已记录单位[player][i]);
                if(u<=0 || u>=UNIT_COUNT) { n4_adapterError="science unit vocabulary";return false; }
                n5_templates[459+u]+=1;
            }
            i+=1;
        }
    }
    if(hero==39 || hero==56) {
        group=0;
        while(group<=gv_玩家利用的临时卡牌数量[player]) {
            i=1;
            while(i<=gv_tempCard[player][group].lv_units) {
                u=N5MenuUnitIndex(gv_tempCard[player][group].lv_unitType[i]);
                if(u<=0 || u>=UNIT_COUNT) { n4_adapterError="temporary unit vocabulary";return false; }
                n5_templates[459+u]+=1;i+=1;
            }
            group+=1;
        }
    }
    if(hero==55) {
        i=1;
        while(i<=gv_医疗机记录数量_存储卡牌[player]) {
            id=N4ModelTemplate(gv_医疗机记录卡牌模板索引_储存卡牌[player][i]);
            if(id<=0 || id>=301) { n4_adapterError="medivac inventory template";return false; }
            n5_templates[STOCK_START+id]+=1;i+=1;
        }
    }
    if(hero==60) {
        i=0;while(i<4) {
            offer=gv_亚顿之矛兑换内容索引[player][i+1];
            kind=gv_亚顿之矛已设计兑换内容[offer].lv_类型;
            id=gv_亚顿之矛已设计兑换内容[offer].lv_值;
            if(kind==ge_亚顿之矛兑换内容类型_获得卡牌) { kind=1;id=N4ModelTemplate(id); }
            else if(kind==ge_亚顿之矛兑换内容类型_获得升级) { kind=3; }
            else { n4_adapterError="adun offer kind";return false; }
            if(id<=0 || (kind==1 && id>=301) || (kind==3 && id>40)) { n4_adapterError="adun offer identity";return false; }
            n5_templates[OFFER_START+i*3]=kind;
            n5_templates[OFFER_START+i*3+1]=id;
            n5_templates[OFFER_START+i*3+2]=gv_亚顿之矛已设计兑换内容[offer].lv_费用;
            i+=1;
        }
    }
    return true;
}
'''.replace('i<4','i<'+str(offer_rows)).replace('MEMORY_END',str(459+unit_count+301+3*offer_rows)).replace('UNIT_COUNT',str(unit_count)).replace('STOCK_START',str(459+unit_count)).replace('OFFER_START',str(459+unit_count+301))
