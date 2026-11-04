"""Typed 44-hero state queries. These expressions never execute game events."""
from pathlib import Path
import re
from .source import function_body, hook_function, resolve_identifiers


ALIASES = {
    '解放者': ('ge_角色id_解放者战机模式', 'ge_角色id_解放者防卫模式'),
    '凯瑞甘': ('ge_角色id_凯瑞甘T', 'ge_角色id_凯瑞甘Z'),
    '汉森博士': ('ge_角色id_汉森博士T', 'ge_角色id_汉森博士Z'),
}
STAGES = {'雷诺':1, '探机':2, '大力神':3, '机械哨兵':5, '虫后':6,
          'SCV':7, '不朽者':8, '医疗兵':9, '阿巴瑟':10, '维京战机':11,
          '感染虫':12, '斯旺':13}
USED = ('异龙','矿骡','探机','雷诺','大力神','陆战队员','机械哨兵','虫后',
        '进化腔','德拉肯钻机','不朽者','医疗兵','阿巴瑟','巨像','维京战机',
        '感染虫','解放者','战列巡航舰','休伯利安点唱机')
BINDINGS = {
    '副官': {'free_refreshes':'n4_adjutantRefreshes[player]',
           'mineral_bonus':'BoolToInt(gv_副官剩余晶体矿[player][1] > 0)'},
    '米拉': {'mira_tier':'gv_米拉上一张[player]'},
    '响尾蛇': {'used':'BoolToInt(!gv_角色技能已禁用[player][1])',
             'progress':'gv_响尾蛇刷新次数[player][1]'},
    '追猎者': {'progress':'gv_追猎技能进度[player][1]',
             'upgraded':'BoolToInt(!gv_角色技能已禁用[player][1])',
             'first_buy':'BoolToInt(!gv_追猎本回合第一次刷新[player][1])'},
    '锻炉': {'forge_points':'gv_锻炉计数[player][1]'},
    '阿塔尼斯': {'entry_count':'gv_Player_Hero_Var_Int[player][1][ge_HeroVar_Artanis_Int_Artanis_CardCount]',
              'artanis_used':'gv_Player_Hero_Var_Int[player][1][ge_HeroVar_Artanis_Int_Artanis_OperationCount]'},
    '矿骡': {'debt':'BoolToInt(gv_矿骡技能禁用[player][1])'},
    '大力神': {'reserved3':'n4_reserved[player][3]', 'reserved5':'n4_reserved[player][5]',
             'received3':'BoolToInt(n4_reserved[player][3] > 0 && gv_玩家的酒馆等级[player] >= 3)',
             'received5':'BoolToInt(n4_reserved[player][5] > 0 && gv_玩家的酒馆等级[player] >= 5)'},
    '蒙斯克': {'mengsk_cost':'gv_蒙斯克技能费用[player][1]'},
    '机械哨兵': {'sentry_remaining':'gv_机械哨兵次数[player][1]'},
    '使徒': {'adept_charge':'gv_使徒技能充能2[player][1]',
           'adept_ready':'BoolToInt(!gv_角色技能已禁用[player][1])'},
    '飓风': {'used':'BoolToInt(n4_cycloneCommitted[player])', 'excluded_race':'N4ExcludedRace(player)'},
    '进化腔': {'evolution_free':'gv_本回合进化腔免费刷新次数[player]',
             'evolution_refreshes':'gv_本回合进化腔刷新次数[player]'},
    '德拉肯钻机': {'drill_points':'MinI(12,gv_Player_Hero_Var_Int[player][1][ge_角色状态变量德拉肯钻机整数_德拉肯钻机点数])'},
    'SCV': {'scv_charges':'gv_Player_Hero_Var_Int[player][1][ge_角色状态变量SCV整数_SCV剩余技能次数]',
            'scv_uses':'gv_sCV技能次数[player][1]'},
    '阿巴瑟': {'abathur_cost':'gv_阿巴瑟技能费用[player][1]'},
    '巨像': {'colossus_cost':'gv_巨像技能消耗[player][1]'},
    '斯台特曼': {'stetmann_bonus':'BoolToInt(gv_斯台特曼已经提升酒馆等级至4[player])'},
    '星港': {'starport_mode':'N4StarportMode(player)', 'used':'BoolToInt(N4StarportUsed(player))'},
    '凯瑞甘': {'kerrigan_zerg':'BoolToInt(gf_playerToHeroId(player,1) == ge_角色id_凯瑞甘Z)',
             'kerrigan_buys':'gv_凯瑞甘英雄进度[player][1]'},
    '解放者': {'liberator_defender':'BoolToInt(gf_playerToHeroId(player,1) == ge_角色id_解放者防卫模式)'},
    '干扰者': {'disruptor_charges':'gv_Player_Hero_Var_Int[player][1][ge_HeroVar_Artanis_Int2_Artanis_CardCount]',
             'disruptor_six':'BoolToInt(gv_干扰者已经提升酒馆等级至6[player])'},
    '飞蛇': {'used':'BoolToInt(gv_飞蛇使用技能剩余次数[player][1] == 0)',
           'viper_discount_used':'BoolToInt(gv_飞蛇上次生效回合[player] == gv_回合数)'},
    '汉森博士': {'hanson_zerg':'BoolToInt(gf_playerToHeroId(player,1) == ge_角色id_汉森博士Z)',
               'hanson_pending':'gv_汉森博士研究课题当前可以选择次数[player]',
               'hanson_reward':'BoolToInt(gv_汉森博士T下回合开始获得STTM[player])',
               **{'hanson_research'+str(i):f'BoolToInt(gv_汉森博士研究课题[player][{i}])' for i in range(1,6)}},
}


def emit(schema):
    ids = schema['hero_ids']
    fields = schema['hero_features']
    lines = ['int[46] n4_heroValues;', 'int[17] n4_heroStage;', 'int[17] n4_heroSource;',
             'int[17] n4_adjutantRefreshes;', 'int[17][6] n4_reserved;',
             'bool[17] n4_cycloneCommitted;',
             'int[17] n4_starportCommittedRound;',
             'bool N4StarportUsed (int player) { return gv_回合数>0 && n4_starportCommittedRound[player]==gv_回合数; }',
             'int N4ExcludedRace (int player) { int race=0; while(race<4) { if(!gv_商店允许出售某个种族的卡牌[player][race]) { return race+1; } race+=1; } return 0; }',
             'int N4StarportMode (int player) { if(gv_星港变化单位类型[player]=="Wraith") { return 0; } if(gv_星港变化单位类型[player]=="VikingFighter") { return 1; } if(gv_星港变化单位类型[player]=="Banshee") { return 2; } return 3; }',
             'bool N4HeroAvailable (int player);',
             'void N4ReadHero (int player) { int i=0; while(i<46) { n4_heroValues[i]=0; i+=1; }']
    for hero in ids:
        values = {}
        if hero in USED: values['used']='BoolToInt(gv_角色技能已禁用[player][1])'
        values.update(BINDINGS.get(hero,{}))
        if not values: continue
        lines.append(f'if(n4_heroes[0]=={ids[hero]}) {{')
        lines += [f'n4_heroValues[{fields.index(feature)}]={expression};' for feature,expression in values.items()]
        lines.append('}')
    lines += [f'n4_heroValues[{fields.index("stage")}]=n4_heroStage[player];',
              f'n4_heroValues[{fields.index("source")}]=n4_heroSource[player];',
              f'if(n4_heroStage[player]==4) {{ n4_heroValues[{fields.index("used")}]=0; }}',
              'n4_heroValues[0]=BoolToInt(N4HeroAvailable(player));',
              'i=0; while(i<46) { n4_heroFeatures[0][i]=N4LogInt(n4_heroValues[i]); i+=1; }', '}']
    code = (Path(__file__).with_name('heroes.galaxy.in')).read_text('utf8')
    # Readable labels are replaced explicitly, not guessed from dialog text.
    code=re.sub(r'HERO\("([^"]+)"\)',lambda m:str(ids[m[1]]),code)
    code=re.sub(r'FEATURE\("([^"]+)"\)',lambda m:str(fields.index(m[1])),code)
    return '\n'.join(lines)+'\n'+code


def install(source, symbols):
    """Record model memories at original event boundaries, without game writes."""
    inverse = {v:k for k,v in symbols.items()}
    hooks = {
        'gt_副官回合结束阶段_Func': 'if(runActions) { N4RememberAdjutant(heroTriggerEventCurrentPlayer); }',
        'gt_延迟获取卡牌奖励触发器3_Func': 'if(runActions) { N4RememberReserve(gv_选择对话框触发玩家,3,gv_选择对话框触发选项值); }',
        'gt_延迟获取卡牌奖励触发器5_Func': 'if(runActions) { N4RememberReserve(gv_选择对话框触发玩家,5,gv_选择对话框触发选项值); }',
        'gt_飓风响应触发器_Func': 'if(runActions) { N4RememberCyclone(gv_选择对话框触发玩家,true); }',
    }
    for logical, addition in hooks.items():
        start,end,body = function_body(source,inverse[logical])
        position = body.rfind('    return true;')
        if position < 0:
            raise ValueError('Missing callback completion: '+logical)
        body = body[:position]+resolve_identifiers(addition,symbols,source)+'\n'+body[position:]
        source = source[:start]+body+source[end:]
    # Only a real, non-frozen and non-prohibited stock operation resets this
    # model memory. The original deal function owns those guards.
    physical = inverse['gf_从卡池中抽取卡牌到陈列柜台']
    start,end,body = function_body(source,physical)
    player = re.search(r'int (\w+)',body.split('{',1)[0])[1]
    # Follow the actual assignment of a newly drawn shop template; the hook is
    # idempotent when a deal contains several slots.
    stock = inverse['gf_设置商品模板']
    from .source import transform_calls
    body = transform_calls(body,stock,lambda args: stock+'('+','.join(args)+'); N4RememberCyclone('+player+',false)')
    source = source[:start]+body+source[end:]
    prototypes = '''void N4RememberAdjutant (int player);
void N4RememberReserve (int player, int tier, int actual);
void N4RememberCyclone (int player, bool used);
'''
    return prototypes+source
