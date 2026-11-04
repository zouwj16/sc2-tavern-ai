"""AI-only jukebox legality keeps native options/indices intact."""
from pathlib import Path

from sc2shop.galaxy import Program, VM
from scripts.map_policy.v4.adapters.source import function_body


def test_native_menu_values_current_tier_and_existing_disabled_options(tmp_path):
    root=Path(__file__).resolve().parents[2]
    source=(root/'scripts/map_policy/v4/adapters/choices.galaxy.in').read_text('utf8')
    body=function_body(source,'N4ChoiceAllowed')[2].replace('TOKEN("choice:hero_jukebox_tier")','123').replace('TOKEN("choice:hero_starport")','125')
    names={'lv_值':'value','lv_接受鼠标':'enabled','lv_所有选项':'options',
           'gv_所有选择对话框':'dialogs','gv_玩家的酒馆等级':'tavern'}
    for old,new in names.items():body=body.replace(old,new)
    path=tmp_path/'choices.galaxy'
    path.write_text('''struct Option { int value; bool enabled; };
struct Choice { Option[33] options; };
Choice[17][31] dialogs;
int[17] tavern;
int n4_choice; int n4_choiceKind;
int N4StarportMode (int player) { return 0; }
'''+body,encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals
    g['n4_choice']=2;g['n4_choiceKind']=123
    for tavern in range(1,7):
        g['tavern'][1]=tavern
        options=g['dialogs'][1][2]['options']
        # Deliberately permute stored values: don't assume the action index is a tier.
        for slot,tier in enumerate((3,1,6,2,5,4),1):
            options[slot]['value']=tier;options[slot]['enabled']=True
            assert vm.call('N4ChoiceAllowed',1,slot)==(tier==tavern)
            assert options[slot]['enabled'] is True
            options[slot]['enabled']=False
            assert not vm.call('N4ChoiceAllowed',1,slot)
            options[slot]['enabled']=True
    g['n4_choiceKind']=124
    assert all(vm.call('N4ChoiceAllowed',1,i) for i in range(1,7))
    # The observation flag and policy mask share this predicate, with no mutation
    # of native UI state and no compacting/reordering of lower-tier options.
    assert 'n4_cards[row][39]=N4LogInt(BoolToInt(N4ChoiceAllowed(player,slot)))' in source
    adapter=(root/'scripts/map_policy/v4/adapters/v13516.galaxy.in').read_text('utf8')
    assert 'n4_mask[52+i]=N4ChoiceAllowed(player,N4ChoiceEntry(i))' in adapter
