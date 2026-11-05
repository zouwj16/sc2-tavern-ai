from pathlib import Path
import re
from sc2shop.galaxy import Program, VM
from scripts.map_policy.v4.adapters.source import function_body


def test_starport_round_memory_and_native_menu_values(tmp_path):
    root=Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/adapters'
    choices=(root/'choices.galaxy.in').read_text('utf8')
    heroes=(root/'heroes.galaxy.in').read_text('utf8')
    # Execute production helper bodies, with a small successful/failed native callback.
    code='''struct Option { int value; bool enabled; };
struct Choice { Option[33] options; };
Choice[17][31] dialogs;
int[17] tavern; int[17] mode; int[17] money;
int[17] n4_starportCommittedRound; int[1] n4_heroes;
int round; int n4_choice; int n4_choiceKind; bool success=true;
int N4StarportMode (int player) { return mode[player]; }
bool N4StarportUsed (int player) { return round>0 && n4_starportCommittedRound[player]==round; }
void NativeChoose (int player, int choice, int entry) { if(success) { mode[player]=dialogs[player][choice].options[entry].value; } }
'''
    code+='\n'.join(function_body(choices,n)[2] for n in ('N4ChoiceAllowed','N4CommitChoice'))
    code+=function_body(heroes,'N4HeroAvailable')[2]
    code=re.sub(r'HERO\("([^"]+)"\)',lambda m:'1' if m[1]=='星港' else '2',code)
    code=re.sub(r'TOKEN\("([^"]+)"\)',lambda m:'123' if m[1]=='choice:hero_starport' else '124',code)
    for old,new in {'gv_所有选择对话框':'dialogs','lv_所有选项':'options','lv_接受鼠标':'enabled','lv_值':'value','gv_玩家的酒馆等级':'tavern','gv_玩家的晶体矿数':'money','gv_回合数':'round','gf_选择对话框执行选择':'NativeChoose'}.items():code=code.replace(old,new)
    code=re.sub(r'[^\W\d]\w*',lambda m:m[0] if m[0].isascii() else 'u'+m[0].encode().hex(),code)
    path=tmp_path/'starport.galaxy';path.write_text(code,'utf8')
    vm=VM(Program(path),None);g=vm.globals
    g['n4_heroes'][0]=1;g['n4_choice']=2;g['n4_choiceKind']=123;g['round']=8
    options=g['dialogs'][1][2]['options']
    for index,value in enumerate((2,0,3,1),1):
        options[index]['value']=value;options[index]['enabled']=True
    assert vm.call('N4HeroAvailable',1)
    assert [vm.call('N4ChoiceAllowed',1,i) for i in range(1,5)]==[True,False,True,True]
    g['success']=False;vm.call('N4CommitChoice',1,2,1)
    assert not vm.call('N4StarportUsed',1)
    g['success']=True;vm.call('N4CommitChoice',1,2,1)
    assert vm.call('N4StarportUsed',1) and not vm.call('N4HeroAvailable',1)
    assert not vm.call('N4StarportUsed',2)
    assert not vm.call('N4ChoiceAllowed',1,1)
    assert all(options[i]['enabled'] for i in range(1,5))
    g['round']=9;assert vm.call('N4HeroAvailable',1)
    g['round']=15;assert vm.call('N4HeroAvailable',1)
    g['round']=16;assert not vm.call('N4HeroAvailable',1)
