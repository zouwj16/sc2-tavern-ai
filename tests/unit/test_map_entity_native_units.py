"""Native card lists preserve duplicate counts, derived cards and vocabulary."""
from pathlib import Path
from sc2shop.galaxy import Program,VM


def machine(tmp_path):
    prefix='''struct Card { int lv_index; int lv_units; string[201] lv_unitType; };
Card[2][8] gv_cards_of_players;int[7][241] n5_counts;string n4_adapterError;
'''
    path=tmp_path/'units.galaxy'
    path.write_text(prefix+Path('scripts/map_policy/entity/native_units.galaxy.in').read_text('utf8'),encoding='utf8')
    vm=VM(Program(path),None)
    vm.overrides['DataTableGetInt']=lambda _,key:{'N5/unit/Ultralisk2':19,'N5/unit/Ultralisk':20,'N5/unit/Viper':240}.get(key,0)
    return vm


def test_native_lists_counts_derived_cards_and_changed_units(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    card=g['gv_cards_of_players'][1][1];card['lv_index']=1;card['lv_units']=3
    card['lv_unitType'][1]='Ultralisk2';card['lv_unitType'][2]='Ultralisk2';card['lv_unitType'][3]='Viper'
    derived=g['gv_cards_of_players'][1][7];derived['lv_index']=-2;derived['lv_units']=1;derived['lv_unitType'][1]='Ultralisk'
    assert vm.call('N5ReadNativeUnitCounts',1)
    assert g['n5_counts'][0][19]==2 and g['n5_counts'][0][20]==0 and g['n5_counts'][0][240]==1
    assert g['n5_counts'][6][20]==1
    card['lv_units']=1;card['lv_unitType'][1]='Viper';derived['lv_index']=0
    assert vm.call('N5ReadNativeUnitCounts',1)
    assert g['n5_counts'][0][19]==0 and g['n5_counts'][0][240]==1 and g['n5_counts'][6][20]==0


def test_menu_sentinel_and_board_unknown_or_overflow(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    assert vm.call('N5MenuUnitIndex','')==0
    assert vm.call('N5MenuUnitIndex','Viper')==240
    assert vm.call('N5MenuUnitIndex','OutsideVocabulary')==241
    card=g['gv_cards_of_players'][1][1];card['lv_index']=1;card['lv_units']=1;card['lv_unitType'][1]='OutsideVocabulary'
    assert not vm.call('N5ReadNativeUnitCounts',1)
    assert g['n4_adapterError']=='native entity unknown unit vocabulary'
    card['lv_units']=201
    assert not vm.call('N5ReadNativeUnitCounts',1)
    assert g['n4_adapterError']=='native entity unit capacity'
