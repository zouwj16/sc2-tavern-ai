"""Read-only presentation of source records, following the map's UI dispatch.

Choice types: readable Galaxy 50609-50625. Card descriptions and task counters:
65810-65897. No display callback is executed to derive economy state.
"""
from .transaction import transaction
from collections import Counter


def board_power(env):
    """Current board value without attribute-upgrade multipliers."""
    with transaction(env.runtime.host, rollback=True):
        units = Counter()
        value = 0
        cards = env._p('gv_cards_of_players')
        sacrifice = env._p('gv_献祭卡牌额外资源')
        for slot in range(1, 8):
            card = cards[slot]
            if not card['lv_index']:
                continue
            units.update(card['lv_unitType'][i] for i in range(1, card['lv_units'] + 1)
                         if not card['lv_unitType2'][i])
            value += int(sacrifice[slot])
        return value + sum(count * int(env.runtime.call('gf_GetUnitTypeValue', 1, unit))
                           for unit, count in units.items())


def upgrade_view(env, index):
    row = env.runtime.get('gv_所有卡牌升级')[index]
    f = env._field
    return {'id': index, 'name': f(row, 'lv_升级名称') or '',
            'description': f(row, 'lv_升级介绍') or ''}


def card_view(env, card, zone):
    r = env.runtime
    with transaction(r.host, rollback=True):
        description = r.call('gf_获取卡牌描述', 1, card, zone == 'shop', zone == 'reserve', False)
        tasks = []
        for i in range(1, r.call('gf_获得子特效字符串数量', card['lv_specialString']) + 1):
            effect = r.call('gf_获得子特效字符串', card['lv_specialString'], i)
            if r.call('gf_子特效字符串的第n个关键词', effect, 1) != r.get('gv__任务'):
                continue
            condition = r.call('gf_子特效字符串的第n个关键词', effect, 2)
            slot = int(r.call('gf_子特效字符串的关键词第n个内部', condition, 2))
            target = int(r.call('gf_子特效字符串的关键词第n个内部', condition, 3))
            current = card['lv_customValue1'][slot]
            tasks.append({'slot': slot, 'current': current, 'target': target,
                          'completed': current >= target})
        return {'description': description or '', 'tasks': tasks,
                'upgrades': [upgrade_view(env, card['lv_effect'][i]) for i in range(1, card['lv_effects'] + 1)]}


def choice_view(env, record):
    r, f = env.runtime, env._field
    with transaction(r.host, rollback=True):
        options = []
        for index in range(1, f(record, 'lv_选项数量') + 1):
            row = f(record, 'lv_所有选项')[index]
            kind, value = f(row, 'lv_类型'), f(row, 'lv_值')
            option = {'index': index, 'type': kind, 'value': value,
                      'enabled': bool(f(row, 'lv_接受鼠标')),
                      'title': f(row, 'lv_标题') or '', 'description': f(row, 'lv_文本') or '',
                      'top_left': f(row, 'lv_文本左上角') or '',
                      'top_right': f(row, 'lv_文本右上角') or ''}
            if kind in (1, 2):
                card = env._card(r.get('gv_所有卡牌模板')[value], 'shop')
                option.update(title=card['name'], description=card['description'], card=card)
            elif kind in (3, 4):
                upgrade = upgrade_view(env, value)
                option.update(title=upgrade['name'], description=upgrade['description'], upgrade=upgrade)
            # A default option can intentionally have only body text.
            option['title'] = option['title'] or option['description'] or '未提供说明'
            options.append(option)
        return {'title': f(record, 'lv_标题') or '请选择', 'options': options,
                'button': {'label': f(record, 'lv_下方按钮文本') or '',
                           'description': f(record, 'lv_下方按钮提示说明') or ''},
                'button2': {'label': f(record, 'lv_下方按钮文本2') or '',
                            'description': f(record, 'lv_下方按钮提示说明2') or ''}}
