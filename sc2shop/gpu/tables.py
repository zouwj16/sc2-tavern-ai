"""Compile immutable game metadata once, before allocating device worlds.

Names and Python mappings are confined to this setup module. Kernels use
integer IDs, dense tables and template-specialized rules, never a rule VM.
"""
from dataclasses import dataclass
import ast
import json
import inspect
from pathlib import Path
import re

import numpy as np

from sc2shop.native import heroes
from sc2shop.native.rules import load_rules
from sc2shop.native.card_bans import REMOVED_CARDS


ATTRIBUTES = ('Light', 'Armored', 'Biological', 'Mechanical', 'Psionic',
              'Massive', 'Heroic', 'Structure')
PLAYER_ALIASES = {
    'TIER': 'gv_玩家的酒馆等级',
    'MINERALS': 'gv_玩家的晶体矿数',
    'MINERAL_CAP': 'gv_玩家的晶体矿上限',
    'GAS': 'gv_玩家的瓦斯数',
    'GAS_CAP': 'gv_玩家的瓦斯上限',
    'GAS_INCOME': 'gv_玩家每回合瓦斯补充数',
    'TAVERN_COST': 'gv_玩家的升级费用',
    'FREE_REFRESH': 'gv_玩家免费刷新次数',
    'TEMP_REFRESH': 'gv_玩家免费刷新次数之中仅限本回合的部分',
    'REFRESH_COST': 'gv_玩家主动刷新陈列商品需要晶体矿数',
    'FROZEN': 'gv_陈列商品被锁定',
    'BLOCK_REFRESH': 'gv_阻止玩家刷新',
    'BLOCK_BUY': 'gv_阻止购买卡牌',
    'BLOCK_DEAL': 'gv_阻止补充卡牌',
    'CAN_UPGRADE': 'gv_本次升级酒馆等级可进行',
    'UPGRADE_CAP': 'gv_卡牌的升级数量的当前上限',
    'UPGRADE_GAS': 'gv_玩家升级需要的瓦斯数',
    'PRICE': 'gv_玩家目前卡牌价格不包括三连每次购买完之后就恢复为3',
    'TRIPLE_PRICE': 'gv_玩家目前三连价格每次购买完之后就恢复为3',
    'SALE_MINERALS': 'gv_玩家出售上场卡牌的晶体矿数',
    'RESERVE_SALE_MINERALS': 'gv_玩家出售暂存卡牌获得晶体矿',
    'SELECTED_CARD': 'gv_玩家已选择的卡牌',
    'SELECTED_GOOD': 'gv_玩家已选择的陈列商品',
    'LAST_ENTERED': 'gv_玩家的上一个新场上卡牌当时的位置',
    'BUY_MODE': 'gv_玩家购买状态1购买2暂存3三连',
}


def identifier(value):
    return re.sub('[^a-zA-Z0-9_]', '_', value)


def fnv1a(value):
    result = 2166136261
    for byte in value.encode('utf-8'):
        result = ((result ^ byte) * 16777619) & 0xffffffff
    return result


def runtime_player_keys(rules):
    """Omit exported UI-only counters unused by handwritten execution."""
    native = Path(__file__).parents[1] / 'native'
    excluded = {'structured_observation_v2.py', 'validation.py', 'rules.py',
                'compiled_backend.py', 'snapshot_copy.py', 'state.py'}
    literals = set()
    for path in native.glob('*.py'):
        if path.name in excluded:
            continue
        literals.update(n.value for n in ast.walk(ast.parse(path.read_text('utf-8')))
                        if isinstance(n, ast.Constant) and isinstance(n.value, str))
    # Training wrappers participate in reward and action rules.
    path = native.parent / 'rl/native_environment.py'
    literals.update(n.value for n in ast.walk(ast.parse(path.read_text('utf-8')))
                    if isinstance(n, ast.Constant) and isinstance(n.value, str))
    ui_only = {'gv_刚才卡牌单位变更_ui用', 'gv_特殊消息被占用'}
    return tuple(sorted(((literals | set(PLAYER_ALIASES.values()))
                        & rules.observation_defaults['player'].keys()) - ui_only))


@dataclass
class Tables:
    arrays: dict
    units: dict
    players: dict
    positions: dict
    hero_fields: dict
    header: str
    fingerprint: str

    def save(self, destination):
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        np.savez(destination / 'tables.npz', **self.arrays)
        (destination / 'generated_tables.h').write_text(self.header, encoding='utf-8')
        (destination / 'table_names.json').write_text(json.dumps(dict(
            units=self.units, players=self.players, positions=self.positions,
            hero_fields=self.hero_fields, fingerprint=self.fingerprint),
            ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def compile_tables():
    rules = load_rules()
    unit_ids = {name: index + 1 for index, name in enumerate(sorted(rules.units))}
    players = {key: index for index, key in enumerate(runtime_player_keys(rules))}
    positions = {}
    position_defaults = []
    for name, values in rules.observation_defaults['positions'].items():
        positions[name] = len(position_defaults)
        position_defaults.extend(values)
    hero_names = tuple(dict.fromkeys((*heroes.FEATURES,
        'jukebox_restore_round', 'jukebox_restored', 'jukebox_picks',
        'jukebox_pick1', 'jukebox_pick2', 'jukebox_pick_round1', 'jukebox_pick_round2')))
    hero_names += tuple('aldaris_discount' + str(i) for i in range(1, 9))
    hero_fields = {name: index for index, name in enumerate(hero_names)}
    pool_size = rules.schema['pool_size']
    from .role_ids import ARTANIS_GUARD_ROLE_ID
    if not 0 < ARTANIS_GUARD_ROLE_ID < pool_size or ARTANIS_GUARD_ROLE_ID in rules.templates:
        raise ValueError('Artanis Guard observation role must use a reserved template ID')
    # Integer template columns: present,tier,race,identity,subtype,pack,flags,
    # unit_count,upgrade_count,formal_copies,tags. No runtime text/phantom field.
    templates = np.zeros((pool_size, 11), np.int32)
    template_units = np.zeros((pool_size, 200), np.uint16)
    template_custom = np.zeros((pool_size, 26), np.int32)
    template_upgrades = np.zeros((pool_size, 10), np.int32)
    counts = {1: 16, 2: 15, 3: 13, 4: 11, 5: 9, 6: 6, 7: 12}
    for index, template in rules.templates.items():
        card = template.data
        policy = rules.packs[str(template.pack)]['pool_policy']
        copies = (policy['lv_固定卡池数量'] if policy['lv_是否固定卡池数量']
                  else int(counts.get(template.tier, 0) * policy['lv_卡池比例']))
        if template.identity in (2, 3, 4) or template.tier > 6 or index in REMOVED_CARDS:
            copies = 0
        flags = sum(int(card[name]) << bit for bit, name in enumerate((
            'lv_evolved', 'lv_evolved2', 'lv_evolved3', 'lv_unitType3', 'lv_units2')))
        templates[index] = (1, template.tier, template.race, template.identity,
            template.subtype, template.pack, flags, card['lv_units'],
            card['lv_effects'], copies, sum(1 << tag for tag in template.tags))
        for j in range(card['lv_units']):
            template_units[index, j] = unit_ids[card['lv_unitType']['values'][str(j + 1)]]
        for j in range(card['lv_effects']):
            template_upgrades[index, j] = card['lv_effect']['values'][str(j + 1)]
        template_custom[index, :21] = [card['lv_customValue1']['values'].get(str(j), 0) for j in range(21)]
        template_custom[index, 21:] = [card['lv_customValue' + str(j)] for j in range(2, 7)]
    # Attributes, special, ground, air, ranged are immutable integer masks.
    unit_flags = np.zeros(len(unit_ids) + 1, np.int32)
    unit_values = np.zeros((len(unit_ids) + 1, 4), np.float32)
    terrazine = np.zeros(len(unit_ids) + 1, np.float32)
    filters = rules.unit_filters
    for name, index in unit_ids.items():
        unit = rules.units[name]
        info = rules.economy['units'][name]
        unit_flags[index] = sum(int(unit['attributes'][a]) << bit for bit, a in enumerate(ATTRIBUTES))
        for bit, value in enumerate((info['special'], filters.ground[name], filters.air[name], filters.ranged[name]), 8):
            unit_flags[index] |= int(value) << bit
        unit_flags[index] |= int(rules.generated['movers'].get(name) != 'Ground') << 12
        unit_flags[index] |= int(info['user1']) << 14
        unit_values[index] = (rules.economic_unit_values[name], rules.reward_unit_values[name],
                              info['life_max'], info['shields_max'])
        terrazine[index] = info['terrazine']
    elite = np.zeros(len(unit_ids) + 1, np.int32)
    for row in rules.static_arrays['gv_精英单位类型']['values'].values():
        elite[unit_ids[row['lv_原类型']]] = unit_ids[row['lv_精英变种']]
        unit_flags[unit_ids[row['lv_精英变种']]] |= 1 << 13
    from sc2shop.native.mechanics import MORPH_PARTNERS
    morph = np.zeros_like(elite)
    for first, second in MORPH_PARTNERS.items():
        morph[unit_ids[first]] = unit_ids[second]
    upgrade_definitions = np.zeros((101, 2), np.int32)
    for key, definition in rules.upgrades.items():
        upgrade_definitions[int(key)] = (definition['lv_升级BUFF'], definition['lv_不可叠加'])
    from sc2shop.native.events import HANDLERS, EventKind
    subscriptions = np.zeros(pool_size, np.uint64)
    for id, handler in HANDLERS.items():
        tree = ast.parse(inspect.getsource(handler))
        events = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                  and isinstance(n.value, ast.Name) and n.value.id == 'EventKind'}
        subscriptions[id] = sum(1 << (EventKind[name].value - 1) for name in events)
        if not events and any(isinstance(n, ast.Call) for n in ast.walk(tree)):
            subscriptions[id] = (1 << len(EventKind)) - 1
    arrays = dict(templates=templates, template_units=template_units,
        template_custom=template_custom, template_upgrades=template_upgrades,
        unit_flags=unit_flags, unit_values=unit_values,
        player_defaults=np.array([rules.observation_defaults['player'][k] for k in players], np.float32),
        position_defaults=np.array(position_defaults, np.float32),
        elite=elite, morph=morph, upgrade_definitions=upgrade_definitions,
        terrazine=terrazine, subscriptions=subscriptions)
    header = ['#pragma once', '// Generated once from current static game rules.',
        f'constexpr int TEMPLATE_COUNT={pool_size}, UNIT_COUNT={len(unit_ids)+1}, HERO_COUNT={len(heroes.NAMES)};',
        f'constexpr int PLAYER_COUNT={len(players)}, POSITION_COUNT={len(position_defaults)}, HERO_FIELDS={len(hero_fields)};',
        f'constexpr int ARTANIS_GUARD_ROLE_ID={ARTANIS_GUARD_ROLE_ID};']
    header += [f'constexpr int U_{identifier(name)}={index};' for name, index in unit_ids.items()]
    header += [f'constexpr int P_{alias}={players[key]};' for alias, key in PLAYER_ALIASES.items()]
    header += [f'constexpr int H_{name.upper()}={index};' for name, index in hero_fields.items()]
    effect_groups={}
    groups=[0]*pool_size
    for id,template in rules.templates.items():
        text=template.data['lv_specialString']
        groups[id]=effect_groups.setdefault(text,len(effect_groups)+1)
    header += ['__device__ __constant__ int THOR_EFFECT_GROUP[]={'+','.join(map(str,groups))+'};']
    from sc2shop.native import heroes_third, heroes_second
    for label in ('NORMAL', 'MEDIUM', 'BIG'):
        rows = getattr(heroes_third, label)
        header += [f'constexpr int EVOLUTION_{label}_COUNT={len(rows)}, EVOLUTION_{label}_WEIGHT={sum(w for _, w in rows)};',
            f'__device__ __constant__ int EVOLUTION_{label}[][2]={{' + ','.join(
                '{' + str(unit_ids[u]) + ',' + str(w) + '}' for u, w in rows) + '};']
    header += ['__device__ __constant__ int MENGSK_CONVERSIONS[][2]={' + ','.join(
        '{' + str(unit_ids[a]) + ',' + str(unit_ids[b]) + '}' for a, b in heroes_second.MENGSK_CONVERSIONS) + '};',
        f'constexpr int MENGSK_CONVERSION_COUNT={len(heroes_second.MENGSK_CONVERSIONS)};']
    families = {'terran': 1, 'cards': 2, 'zerg': 3, 'protoss': 4, 'dark': 5,
                'primal': 6, 'special': 7, 'champions': 8, 'choices': 9, 'targets': 10}
    dispatch = [0] * pool_size
    for id, handler in HANDLERS.items():
        module = handler.__module__.rsplit('.', 1)[-1]
        dispatch[id] = {1: 1, 23: 2, 67: 0, 109: 10}[id] if module == 'events' else families[module]
    header += ['__device__ __constant__ int DISPATCH_FAMILY[]={' + ','.join(map(str, dispatch)) + '};']
    from sc2shop.native.mechanics import TARGETED
    header += ['__host__ __device__ constexpr bool targeted(int id){switch(id){' +
               ''.join(f'case {id}:' for id in sorted(TARGETED)) + 'return true;default:return false;}}']
    excluded_random = {'HerculesLanderFlying', 'Tosh', 'PlanetaryFortress2', 'NarudXelNaga',
        'KerriganChar', 'KerriganGhostLab', 'HerculesLanderFlying2', 'SiegeTankSieged',
        'SiegeBreakerSieged', 'MengskSiegeTankSieged', 'Warbot', 'Mothership', 'ArbiterMP',
        'Raynor01', 'WidowMineBurrowed', 'LiberatorAG', 'OpsLiberatorAG', 'ZerglingCarbot',
        'StargateWarp', 'MarineWarfield2'}
    random_units = [unit_ids[name] for name in rules.generated['random_unit_types']
                    if 250 <= rules.economic_unit_values[name] <= 1500 and name not in excluded_random]
    # Static legal vocabulary, including non-shop generation and both sides of
    # elite/morph conversions. Never infer this set from sampled trajectories.
    names_by_identifier={identifier(name):name for name in unit_ids}
    references=set()
    for source in Path(__file__).parent.glob('*.cuh'):
        references.update(re.findall(r'\bU_([A-Za-z0-9_]+)\b',source.read_text(encoding='utf8')))
    policy_ids={unit_ids[names_by_identifier[name]] for name in references}
    policy_ids.update(int(x) for x in template_units.flat if x)
    policy_ids.update(random_units)
    for label in ('NORMAL','MEDIUM','BIG'):
        policy_ids.update(unit_ids[name] for name,_ in getattr(heroes_third,label))
    policy_ids.update(unit_ids[name] for pair in heroes_second.MENGSK_CONVERSIONS for name in pair)
    while True:
        previous=len(policy_ids)
        for transform in (elite,morph):
            for first,second in enumerate(transform):
                if first and second and (first in policy_ids or int(second) in policy_ids):
                    policy_ids.update((first,int(second)))
        if len(policy_ids)==previous:break
    policy_ids=np.array([0,*sorted(policy_ids)],np.int32)
    policy_index=np.zeros(len(unit_ids)+1,np.uint16)
    policy_index[policy_ids]=np.arange(len(policy_ids),dtype=np.uint16)
    arrays.update(policy_unit_ids=policy_ids,policy_unit_index=policy_index)
    header += [f'constexpr int POLICY_UNIT_COUNT={len(policy_ids)};',
        '__device__ __constant__ uint16_t POLICY_UNIT_INDEX[]={' + ','.join(map(str,policy_index)) + '};']
    header += [f'constexpr int RANDOM_UNIT_COUNT={len(random_units)};',
               '__device__ __constant__ int RANDOM_UNITS[]={' + ','.join(map(str, random_units)) + '};']
    menus = []
    for name, menu in rules.generated['choice_labels'].items():
        id = int(name.split('_')[0])
        menus.append((id, int(name.endswith('_gold')), 0, menu['rows']))
    for name, menu in rules.generated['council_second_labels'].items():
        menus.append((146, 0, int(name), menu['rows']))
    header += [f'constexpr int VARIANT_MENU_COUNT={len(menus)};',
        '__device__ __constant__ int VARIANT_MENUS[][4]={' + ','.join(
            '{' + ','.join(map(str, (id, gold, second, len(rows)))) + '}'
            for id, gold, second, rows in menus) + '};']
    modes = {'': 0, 'd': 1, 'dd': 2, '1': 3}
    header += ['__device__ __constant__ int VARIANT_ROWS[][10][8]={' + ','.join(
        '{' + ','.join('{' + ','.join(str(int(v)) for v in (
            row['kind'], row['value'], row.get('affected', 0), row.get('boolean', False),
            row.get('accepts_mouse', True), modes[row.get('value_string', '')], 0, 0)) + '}'
        for row in rows) + '}' for _, _, _, rows in menus) + '};']
    # A literal key compiles to a constant offset. There is no device dictionary.
    header += ['__host__ __device__ constexpr unsigned key_hash(const char* s,unsigned h=2166136261u){return *s?key_hash(s+1,(h^(unsigned char)*s)*16777619u):h;}']
    for name, mapping in [('player_key', players), ('position_key', positions)]:
        header += [f'__host__ __device__ constexpr int {name}(const char* s){{switch(key_hash(s)){{']
        header += [f'case {fnv1a(key)}u:return {value}; // {key}' for key, value in mapping.items()]
        header += ['} return -1;}']
    return Tables(arrays, unit_ids, players, positions, hero_fields,
                  '\n'.join(header) + '\n', rules.fingerprint)
