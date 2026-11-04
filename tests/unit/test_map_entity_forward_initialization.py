from pathlib import Path
from sc2shop.galaxy import Program,VM
from scripts.map_policy.v4.adapters.source import function_body
from scripts.map_policy.entity.contract import KINDS,ROWS


def test_uninitialized_action_coordinates_cannot_silently_infer(tmp_path):
    body=function_body(Path('scripts/map_policy/entity/forward.galaxy.in').read_text('utf8'),'N5ValidateInput')[2]
    code='''bool n5_snapshotReady=true;
int[65] n5_actionKind;int[65] n5_actionRow;int[59] n5_templates;
int[7][241] n5_counts;int[20] n5_menuUnits;bool[88] n4_mask;bool[65] n5_mask;
'''+body
    path=tmp_path/'forward.galaxy';path.write_text(code,encoding='utf8')
    vm=VM(Program(path),None);errors=[];vm.overrides['N4Fail']=errors.append
    vm.globals['n4_mask'][0]=True
    assert not vm.call('N5ValidateInput')
    assert errors==['entity action coordinates not initialized']
    for i,(kind,row) in enumerate(zip(KINDS,ROWS)):
        vm.globals['n5_actionKind'][i]=kind;vm.globals['n5_actionRow'][i]=row
    assert vm.call('N5ValidateInput')
