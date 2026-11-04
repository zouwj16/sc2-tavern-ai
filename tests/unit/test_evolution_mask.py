from pathlib import Path

from sc2shop.galaxy import Program, VM
from sc2shop.native.heroes_third import evolution_target, NORMAL
from sc2shop.rl.native_environment import NativeTrainingEnv
from scripts.map_policy.v4.adapters.source import function_body


def test_exported_conversion_predicate_matches_native(tmp_path):
    env = NativeTrainingEnv(hero='进化腔')
    env.reset(17)
    variants = {r['lv_原类型']: r['lv_精英变种']
                for r in env.rules.static_arrays['gv_精英单位类型']['values'].values()}
    root = Path(__file__).resolve().parents[2]
    source = (root / 'scripts/map_policy/v4/adapters/choices.galaxy.in').read_text('utf8')
    helper = function_body(source, 'N4EvolutionConvertible')[2]
    elite = 'string gf_获得精英变种(string kind) {' + ''.join(
        f'if(kind=="{a}") {{ return "{b}"; }}' for a, b in variants.items()) + 'return kind;}'
    path = tmp_path / 'evolution.galaxy'
    path.write_text('struct Card { int lv_index; int lv_units; string[4] lv_unitType; };\n'
                    'Card[17][8] gv_cards_of_players;\n' +
                    (elite + helper).replace('gf_获得精英变种', 'EliteVariant'), encoding='utf8')
    vm = VM(Program(path), None)
    card = vm.globals['gv_cards_of_players'][1][7]
    card['lv_index'] = 1
    card['lv_units'] = 1
    for original in NORMAL:
        for replacement in ('HotSLeviathan', 'Omegalisk', variants.get(original, original)):
            for kind in (original, variants.get(original, original), 'Larva', 'Marine'):
                card['lv_unitType'][1] = kind
                assert vm.call('N4EvolutionConvertible', 1, original, replacement) == bool(
                    evolution_target(kind, original, replacement, variants))


def test_mask_preserves_indices_and_one_free_exit(tmp_path):
    source=(Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/adapters/choices.galaxy.in').read_text('utf8')
    body=function_body(source,'N4MaskEvolution')[2]
    names={'gv_所有选择对话框':'dialogs','lv_所有选项':'options','lv_值字符串':'value',
           'gf_子特效字符串的第n个关键词':'Keyword','gf_子特效字符串的关键词第n个内部':'Field'}
    for old,new in names.items():body=body.replace(old,new)
    code='''struct Option { string value; }; struct Choice { Option[33] options; };
Choice[17][31] dialogs; int n4_choice; int n4_choiceCount; int[33] n4_choiceEntries; bool[88] n4_mask;
string Keyword (string s, int i) { return s; }
string Field (string s, int i) { return s; }
bool N4EvolutionConvertible (int player, string original, string replacement) { return original=="valid"; }
'''+body
    path=tmp_path/'mask.galaxy';path.write_text(code,'utf8');vm=VM(Program(path),None);g=vm.globals
    g['n4_choice']=1;g['n4_choiceCount']=3
    for i,entry in enumerate((3,1,2),1):
        g['n4_choiceEntries'][i]=entry;g['n4_mask'][52+i]=True
        g['dialogs'][1][1]['options'][entry]['value']='valid' if i==2 else 'invalid'
    g['n4_mask'][85]=True;vm.call('N4MaskEvolution',1)
    assert [g['n4_mask'][52+i] for i in (1,2,3)]==[False,True,False]
    assert g['n4_mask'][85]
    g['dialogs'][1][1]['options'][1]['value']='invalid'
    for i in (1,2,3):g['n4_mask'][52+i]=i!=1
    vm.call('N4MaskEvolution',1)
    assert [g['n4_mask'][52+i] for i in (1,2,3)]==[False,True,False]
