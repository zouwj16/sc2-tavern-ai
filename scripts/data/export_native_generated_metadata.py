"""Offline generated-card display metadata, never executable rule programs."""
import hashlib
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'sc2shop/native/data/generated-v1.json')
    args = parser.parse_args()
    from sc2shop.rl.environment import TrainingEnv
    env = TrainingEnv()
    env.reset(17)
    runtime = env.runtime
    runtime.call('gf_创建虫卵牌', 1)
    egg = env._p('gv_cards_of_players')[1]
    result = dict(format_version=1,
                  manifest_sha256=hashlib.sha256((env.root / 'MANIFEST.json').read_bytes()).hexdigest(),
                  egg=dict(name=egg['lv_name'], effect_text=egg['lv_specialString']),
                  random_unit_types=[runtime.get('gv_所有卡牌的单位类型展示单位')[i]
                                     for i in range(1, runtime.get('gv_所有卡牌的单位数量') + 1)],
                  random_upgrade_bounds=[runtime.get('gv_随机升级起点'), runtime.get('gv_随机升级终点')],
                  queen=dict(name=runtime.host.call('StringExternal', 'Param/Value/0DEFD107'),
                             subtype=runtime.get('ge_卡牌子类_刀锋女王'),
                             effect_text='AuraPurify_false,Psionic,'),
                  fusion_separator=runtime.host.call('StringExternal', 'Param/Value/CBCB5226'),
                  movers={name: runtime.host.catalog.field(name, 'Mover') for name in env.schema['units']},
                  addon_units=[name for name in env.schema['units'] if runtime.call('gf_属于挂件单位', name)])
    # Choice labels and replacement effect text are observation metadata only.
    # The native engine's callbacks are handwritten in Python independently.
    menus, variants, council_second = {}, {}, {}
    labels = {86:'战火xd', 137:'战争动员', 140:'新福尔松', 143:'尼雅德拉', 146:'战争议会'}
    def read_menu(choice):
        rows = env._field(choice, 'lv_所有选项')
        callback = env._field(choice, 'lv_执行选择触发器')
        return dict(callback=callback.name if callback else '',
                    rows=[{key:env._field(rows[i], field) for key,field in
                           [('kind','lv_类型'), ('value','lv_值'), ('affected','lv_受影响值'),
                            ('boolean','lv_布尔'), ('accepts_mouse','lv_接受鼠标'),
                            ('value_string','lv_值字符串'), ('title','lv_标题'), ('text','lv_文本')]}
                          for i in range(1, env._field(choice, 'lv_选项数量') + 1)])
    for template, label in labels.items():
        for gold in (False, True):
            env.reset(17)
            runtime = env.runtime
            runtime.call('gf_EnterACardToABlankPosition', 1, template, 3, True)
            card = env._p('gv_cards_of_players')[3]
            if gold:
                card['lv_evolved'] = True
                runtime.set('gv_奖励效果_玩家', 1)
                runtime.set('gv_奖励效果_卡牌索引', 3)
                runtime.call('gt_奖励触发器_' + label + '_Func', False, True)
                index = env._p('gv_选择对话框有效索引列表')[env._p('gv_选择对话框有效索引列表长度')]
                choice = env._p('gv_所有选择对话框')[index]
            else:
                choice = env._choice()[1]
            menus[str(template) + ('_gold' if gold else '')] = read_menu(choice)
    for template, selections in ((86,(1,2,3)), (140,(1,2)), (143,(1,2)), (146,(1,2,3,4,0))):
        for selection in selections:
            env.reset(17)
            runtime = env.runtime
            runtime.call('gf_EnterACardToABlankPosition', 1, template, 3, True)
            card = env._p('gv_cards_of_players')[3]
            card['lv_evolved'] = selection == 3 if template == 86 else selection == 0
            runtime.set('gv_奖励效果_玩家', 1)
            runtime.set('gv_选择对话框触发玩家', 1)
            runtime.set('gv_选择对话框触发关联值', 3)
            runtime.set('gv_选择对话框触发选项值', selection)
            runtime.set('gv_选择对话框触发选项值字符串', 'd')
            callback = 'gt_响应奖励触发器_' + labels[template] + ('金色' if selection == 0 else '') + '_Func'
            runtime.call(callback, False, True)
            variants[str(template) + '_' + str(selection)] = card['lv_specialString']
            if template == 146 and selection:
                index = env._p('gv_选择对话框有效索引列表')[env._p('gv_选择对话框有效索引列表长度')]
                council_second[str(selection)] = read_menu(env._p('gv_所有选择对话框')[index])
    env.reset(17)
    runtime = env.runtime
    runtime.call('gf_EnterACardToABlankPosition', 1, 23, 1, True)
    card = env._p('gv_cards_of_players')[1]
    before = card['lv_specialString']
    runtime.set('gv_奖励效果_玩家', 1)
    runtime.set('gv_奖励效果_卡牌索引', 1)
    runtime.set('gv_奖励效果_应用位置', '1')
    runtime.call('gt_奖励触发器_星灵科技_Func', False, True)
    result.update(choice_labels=menus, replacement_display_text=variants,
                  council_second_labels=council_second,
                  war_pig_warp_display=card['lv_specialString'][len(before):])
    sales = {}
    for gold in (False, True):
        env.reset(17)
        runtime = env.runtime
        runtime.set('gv_奖励效果_玩家', 1)
        runtime.set('gv_奖励效果_刚才出售的卡牌', 3)
        runtime.set('gv_奖励效果_刚才出售的卡牌具有三连效果', gold)
        runtime.call('gt_奖励触发器_嗔怒_Func', False, True)
        sales['128_gold' if gold else '128'] = read_menu(env._choice()[1])
    result['sale_choices'] = sales
    path = args.output
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    path.with_suffix('.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'\n', encoding='ascii')


if __name__ == '__main__':
    main()
