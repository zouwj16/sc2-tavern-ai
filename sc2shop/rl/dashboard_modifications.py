"""Describe active interventions and verified runtime rules without loading models."""

from sc2shop.rounds import TRAINING_ROUNDS
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def original_unit_values():
    """Map prices for hot overrides outside the historical correction list."""
    path = Path(__file__).resolve().parents[1] / 'native/data/rules-v1.json'
    units = json.loads(path.read_text(encoding='utf-8'))['units']
    return {name: unit['minerals'] + unit['gas'] for name, unit in units.items()}


LIVE_UNIT_NAMES = {
    'Queen': '虫后',
    'Infestor': '感染虫',
    'HunterKiller': '精英刺蛇',
    'InfestedTerranCampaign': '感染人',
    'InfestedTerranCampaignElite': '精英感染人',
    'InfestedAbomination': '畸变体',
    'InfestedAbominationBurrowed': '畸变体（埋地）',
    'InfestedAbominationElite': '精英畸变体',
}

# Original mineral + gas values in the verified map, before reward balancing.
UNIT_VALUES = (
    ('普通维京', 200, ('VikingFighter', 'VikingAssault'), 125, 1),
    ('普通坦克', 275, ('SiegeTank', 'SiegeTankSieged'), 400, 1),
    ('普通歌利亚', 200, ('Goliath', 'Goliath2'), 275, 1),
    ('精英枪兵', 125, ('WarPig',), 175, 1),
    ('帝盾卫兵', 250, ('MengskMarauder',), 350, 1),
    ('牛头人', 550, ('TaurenSpaceMarine',), 600, 1),
    ('雷诺狙击手', 650, ('RaynorCommando',), 1000, 1),
    ('精英风暴', 600, ('TempestPurifier',), 900, 2),
    ('精英虚空', 550, ('VoidRayShakuras',), 600, 2),
    ('精英白球', 650, ('Archon3',), 700, 2),
    ('潜伏者', 300, ('LurkerMP', 'LurkerMPBurrowed', 'Lurker', 'LurkerBurrowed'), 500, 3),
    ('飞蛇', 400, ('Viper',), 500, 3),
    ('普通解放者', 275, ('Liberator', 'LiberatorAG'), 400, 4),
    ('黄昏之翼', 350, ('DuskWing',), 450, 5),
    ('普通隐刀', 250, ('DarkTemplar', 'DarkTemplarShakuras'), 225, 5),
    ('幽魂', 275, ('Spectre',), 500, 6),
)


def describe(config, protocol, live=None):
    if config.get('backend') in ('cuda-jax-ppo','cuda-jax'):
        return describe_cuda(config,protocol)
    rows = []
    desired = (live or {}).get('desired') or {}
    live_values = dict(protocol.get('unit_reward_values') or {})
    live_values.update(desired.get('reward_values') or {})
    def add(identity, label, detail, source='内置规则'):
        rows.append(dict(id=identity, label=label, detail=detail, source=source))
    for plugin in config.get('interventions') or []:
        for op in plugin.get('operations', []):
            if op.get('type') == 'card_pool_copies':
                add(plugin['id']+':'+str(op['card_id']),
                    '{} 卡池 {} 张'.format(op['card_name'], op['copies']),
                    plugin['name']+'：'+plugin['description'], 'JSON 插件')
            else:
                add(plugin.get('id', '?'), plugin.get('name', '未知插件'), '当前看板不支持描述此操作，请查看完整配置。', 'JSON 插件')
    bans = config.get('banned_cards')
    if bans:
        add('banned_cards', '禁用 {} 张卡'.format(len(bans)), '卡牌 ID：'+', '.join(map(str, bans)), '训练配置')
    coefficients = config.get('race_power_coefficients')
    if coefficients:
        names = dict(terran='人族', protoss='神族', zerg='虫族', neutral='中立', infested_terran='感染人族', other='其它')
        add('race_power', '种族系数全部 1' if all(v==1 for v in coefficients.values()) else '种族战力系数修正',
            '、'.join('{} ×{:g}'.format(names.get(k,k),v) for k,v in coefficients.items()), '训练配置')
    balance = protocol.get('unit_reward_balance')
    versions = {'terran-reward-only-v1': 1, **{'unit-reward-only-v'+str(i): i for i in range(2, 7)}}
    version = versions.get(balance, 0)
    values, known = [], set()
    for label, original, units, corrected, introduced in UNIT_VALUES:
        known.update(units)
        if version < introduced and not any(unit in live_values for unit in units):
            continue
        if version >= 5:
            corrected = {'普通坦克': 375, '普通歌利亚': 250}.get(label, corrected)
        effective = {unit: live_values.get(unit, corrected if version >= introduced else original) for unit in units}
        if len(set(effective.values())) == 1:
            values.append('{} {:g} → {:g}'.format(label, original, next(iter(effective.values()))))
        else:
            values.extend('{}（{}） {:g} → {:g}'.format(label, unit, original, value) for unit, value in effective.items())
    for unit, value in live_values.items():
        if unit not in known:
            original = original_unit_values().get(unit)
            label = LIVE_UNIT_NAMES.get(unit, unit)
            values.append('{} {} → {:g}'.format(label, '{:g}'.format(original) if original is not None else '原值未记录', value))
    if values:
        detail = '；'.join(values)
        if protocol.get('stalker_diminishing') == 'stalker-combined-100-half-v1':
            detail += '；普通＋精英追猎者全场合计前100个正常，超出部分按50%计分'
        if protocol.get('crowd_diminishing') == 'ground-crowd-smooth60-v1':
            detail += ('；短射程地面单位（蟑螂、刺蛇、精英刺蛇、破坏者、精英破坏者、追猎、龙骑、不朽、使徒、歌利亚、战狼、旋风）'
                       '按体积和射程折算占用，全场前60个占用正常，之后每多一个占用的计分从100%平滑降向20%（尺度30）；射程和体积升级减少占用')
        add('unit_values', '单位价值修正', detail+'。仅影响奖励，观测不变。')
    heroes = []
    if protocol.get('hero_reward_protocol'):
        heroes.append('坦克、狂热者、泽拉图护盾与射程等英雄规则')
    if 'battery_power_bonus' in protocol:
        heroes.append('护盾电池额外 +{:g}%'.format(100*protocol['battery_power_bonus']))
    if 'drill_points_cap' in protocol:
        heroes.append('钻机点数上限 {:g}{}'.format(protocol['drill_points_cap'], '，超出不退款' if protocol.get('drill_overflow_refund') is False else ''))
    if heroes:
        add('heroes', '英雄专属战力修正', '；'.join(heroes)+'。')
    shield = protocol.get('shield_melee', {})
    if isinstance(shield, dict) and shield:
        add('shield', '额外护盾按对数计分', str(shield.get('shield','')))
        # Old protocols recorded the whole-board melee share as `melee`;
        # current protocols record the ground-only share as `ground_only`.
        # A few legacy snapshots retained only the shield value: display it
        # without inventing a discount or a zero.
        scope = ''
        if 'ground_only' in shield:
            key,label='ground_only','只能对地单位'
            excluded = shield.get('ground_only_excluded_units', [])
            if shield.get('ground_discount_additional_units'):
                label = '受对地折扣单位'
                scope = '普通解放者两种形态及普通战列巡航舰计入，重力支援仍按对空资格计算。'
                if not {'Liberator','LiberatorAG'} & set(shield['ground_discount_additional_units']):
                    scope = '普通战列巡航舰计入，解放者不计入。重力支援仍按对空资格计算。'
            else:
                scope = '可对空单位和解放者不计入。'
            if excluded:
                scope += ('维京、' if 'VikingAssault' in excluded else '') + '虫后、感染虫也排除。'
        elif 'melee' in shield:
            key,label='melee','近战'
        else:
            key=label=None
        if key is not None:
            add(key, '全场'+label+'占比折扣',
                '折扣系数 {:g}，按全场中立基础战力计算{}占比。{}'.format(
                    shield[key],label,scope))
            if 'gravity_full_support_fraction' in shield:
                add('gravity', '重力支持 {:g}% 抵消折扣'.format(100*shield['gravity_full_support_fraction']),
                    '有效重力对空单位达到该占比时抵消全部'+label+'折扣。'+('同卡反甲＋重力也抵消全部折扣。' if shield.get('reflect_gravity_full_relief') else ''))
    if protocol.get('selected_upgrade_coefficients'):
        add('selected_buffs', '指定升级与组合加成', '指定升级系数：'+str(protocol['selected_upgrade_coefficients'])+
            '；反甲剧毒组合 '+str(protocol.get('reflect_poison_synergy'))+'；吞噬首层/追加 '+str(protocol.get('devour_first'))+'/'+str(protocol.get('devour_additional'))+
            '；潜能阳光组合 '+str(protocol.get('potential_sunshine_pair'))+'。完整细则见运行规则。')
    sunshine = protocol.get('sunshine')
    if sunshine:
        add('sunshine', '阳光滋润按加成后血量计分',
            '逐单位按最大生命+护盾，在 50/400/1000/3000 血对应 0/10%/20%/30% 间线性插值，30%封顶；'
            '先抵消内潜配对，配对部分不另加阳光奖励；仅剩余层数计独立恢复。计入蟑螂、锻炉、女王献祭等血量加成。'
            '攻城坦克保留内潜不掉血的例外，阳光计独立恢复。')
    concentration = protocol.get('buff_concentration')
    if concentration:
        add('buff_concentration', '有效战斗 Buff 集中奖励',
            '按卡计数，额外系数 '+str(concentration['bonuses'])+'；排除升级 '+
            str(concentration['excluded_upgrade_ids'])+'，不适用的效果不计；每卡只乘一次。')
    auras = []
    if protocol.get('unit_aura_coefficients'):
        names = {'Raynor01': '雷诺', 'HotSLeviathan': '利维坦', 'ArbiterMP': '仲裁者'}
        auras.append('、'.join('{} +{:g}%'.format(names.get(unit, unit), value*100) for unit, value in protocol['unit_aura_coefficients'].items())+'；同类型只计一次，与卡牌增益相加')
    if 'kerrigan_health_threshold' in protocol:
        auras.append('凯瑞甘：前{:g}血 ×{:g}，超出部分 ×{:g}'.format(protocol['kerrigan_health_threshold'], protocol.get('kerrigan_low', 1.5), protocol.get('kerrigan_high', 1)))
        if 'queen_low' in protocol:
            auras.append('刀锋女王：前{:g}血 ×{:g}，超出部分 ×{:g}'.format(protocol['kerrigan_health_threshold'],protocol['queen_low'],protocol['queen_high']))
        health_parameters=desired.get('reward_parameters') or {}
        cap=health_parameters.get('kerrigan_health_soft_cap',0)
        if cap>0:
            auras[-1]+='；累计生命超过{:g}后的增量收益 ×{:g}'.format(cap,health_parameters.get('kerrigan_health_excess_coefficient',1))
    queen_bonus = (desired.get('reward_parameters') or {}).get('kerrigan_queen_bonus', protocol.get('queen_fixed_power'))
    if queen_bonus is not None:
        auras.append('刀锋女王额外战力 {:g}'.format(queen_bonus))
    if auras:
        add('auras', '单位光环加成', '；'.join(auras)+'。')
    if any(value > 0 for value in (protocol.get('early_tavern_bonuses') or [])):
        add('tavern', '提前升本奖励', '系数 '+str(protocol['early_tavern_bonuses'])+'；完整生效回合 '+str(protocol.get('early_tavern_full_rounds'))+'；衰减回合 '+str(protocol.get('early_tavern_fade_rounds'))+'。')
    if protocol.get('freeze_end_turn'):
        add('freeze', '锁牌仅在主动结束回合生效', str(protocol['freeze_end_turn']))
    if live:
        desired=live.get('desired') or {}
        pending=live.get('pending_episodes',0)
        pool=desired.get('pool_copies') or {};values=desired.get('reward_values') or {}
        weights=desired.get('round_score_weights')
        if pool or values or weights is not None or pending:
            add('live_rules','动态干预第 {} 版'.format(live.get('plan_revision',0)),
                '下一局启用；{} 局等待切换。临时层：{}。'.format(pending,'、'.join(desired.get('active_temporary') or []) or '无'),'热更新')
        for card,count in pool.items():
            label=(live.get('pool_names') or {}).get(card,'卡牌 '+card)
            add('live_pool:'+card,label+' 卡池 {} 张'.format(count),'按默认入池规则应用当前动态覆盖。','热更新')
        if weights is not None:
            add('live_round_weights','动态回合战力权重','；'.join('{}回合 ×{:g}'.format(i,v) for i,v in enumerate(weights,1))+'。仅影响奖励，观测不变。','热更新')
        if live.get('error'):add('live_rejected','配置未应用',live['error']+'；保留上一有效版本。','热更新')
    return rows


def describe_cuda(config, protocol):
    effective=config.get('live_rules_effective') or {}
    # Unit values come from the run's own frozen rules, not the dashboard's
    # current defaults. CUDA fixed configuration has no pending hot-rule swap.
    rows=describe({}, {'unit_reward_values':protocol.get('unit_reward_values') or effective.get('reward_values') or {}})
    def add(identity,label,detail):rows.append(dict(id=identity,label=label,detail=detail,source='训练规则'))
    if config.get('hierarchical_entropy'):
        add('hierarchical_entropy','分层熵','分别鼓励动作类别与类别内探索，避免候选数量多的类别挤压升本等单动作类别。')
    parameters=effective.get('reward_parameters') or {}
    floors=[(r,parameters.get('round%d_power_floor'%r,0)) for r in range(1,TRAINING_ROUNDS+1)]
    coefficient=parameters.get('power_floor_penalty_coefficient',15)
    if coefficient and any(v for _,v in floors):
        add('power_floor','低战力惩罚','；'.join('第{}回合门槛 {:g}'.format(r,v) for r,v in floors if v > 0)+
            '；不足部分 ×{:g} ×该回合权重，在回合结束时扣除。'.format(coefficient))
    bonus=parameters.get('kerrigan_queen_bonus',25000)
    add('queen_bonus','刀锋女王额外战力','额外计入 {:g} 战力。'.format(bonus))
    cap=parameters.get('kerrigan_health_soft_cap',0)
    if cap>0:add('kerrigan_cap','凯瑞甘生命收益衰减','累计生命超过 {:g} 后，增量收益 ×{:g}。'.format(cap,parameters.get('kerrigan_health_excess_coefficient',1)))
    for card,count in (effective.get('pool_copies') or {}).items():
        name=(protocol.get('pool_names') or {}).get(str(card),'卡牌 '+str(card))
        add('pool:'+str(card),name+' 卡池 {} 张'.format(count),'用于训练采样；评估使用正式卡池。')
    weights=config.get('round_score_weights')
    if weights:add('round_weights','回合战力权重','；'.join('第{}回合 ×{:g}'.format(i,v) for i,v in enumerate(weights,1)))
    buffs=effective.get('buff_coefficients') or {}
    for upgrade,values in buffs.items():
        add('buff:'+str(upgrade),'升级 {} 奖励系数'.format(upgrade),json.dumps(values,ensure_ascii=False))
    if config.get('freeze_end_turn'):
        add('freeze','锁牌后结束回合','锁牌后仅允许结束回合；第15回合和空商店不能锁牌。')
    return rows
