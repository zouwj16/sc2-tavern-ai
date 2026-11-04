from pathlib import Path
import re
from sc2shop.galaxy import Program,VM


def identifier(name):
    return ''.join(c if ord(c)<128 else c.encode('utf8').hex().upper() for c in name)


def machine(tmp_path):
    code='''int gv_回合数=8;int[3] gv_选择对话框有效索引列表长度;
int[3] n4_steps;int[3] n4_lastRound;int[3] n4_turnActions;
bool[3][2] gv_战火xd;fixed[1359] n5_features;bool n5_snapshotReady;string n4_adapterError;
'''+Path('scripts/map_policy/entity/native_episode.galaxy.in').read_text('utf8')
    path=tmp_path/'episode.galaxy';path.write_text(re.sub(r'\b\w+\b',lambda m:identifier(m[0]),code),encoding='utf8')
    vm=VM(Program(path),None);vm.overrides.update(N4VersionShopping=lambda p:True,
        N5NativeHeroId=lambda p:49,N5NormalizeInt=lambda v:v,BoolToInt=int,
        N5ReadNativeComponents=lambda p:True)
    return vm


def test_round_pending_and_action_counters(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    g['n4_lastRound'][1]=8;g['n4_turnActions'][1]=7;g['n4_steps'][1]=123
    g[identifier('gv_选择对话框有效索引列表长度')][1]=2
    g[identifier('gv_战火xd')][1][0]=True
    assert vm.call('N5ReadNativeObservation',1)
    assert [g['n5_features'][i] for i in (0,1,2,3,15,338,387,388,389)]==[8,49,7,2,0,0,1,0,123]
    assert g['n5_snapshotReady']
    g[identifier('gv_回合数')]=9
    assert vm.call('N5ReadNativeObservation',1)
    assert g['n5_features'][2]==0 and g['n5_features'][389]==123
    assert g['n4_turnActions'][1]==7 # Snapshot does not mutate scheduler counters.


def test_failure_invalidates_previous_snapshot(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    assert vm.call('N5ReadNativeObservation',1)
    vm.overrides['N4VersionShopping']=lambda p:False
    assert not vm.call('N5ReadNativeObservation',1) and not g['n5_snapshotReady']
    vm.overrides['N4VersionShopping']=lambda p:True
    vm.overrides['N5ReadNativeComponents']=lambda p:False
    assert not vm.call('N5ReadNativeObservation',1) and not g['n5_snapshotReady']


def test_native_extra_rounds_keep_actual_round_without_clamping(tmp_path):
    vm=machine(tmp_path);g=vm.globals
    for current_round in (15,16,20):
        g[identifier('gv_回合数')]=current_round
        assert vm.call('N5ReadNativeObservation',1)
        assert g['n5_features'][0]==current_round
    g[identifier('gv_回合数')]=0
    assert not vm.call('N5ReadNativeObservation',1)
    assert not g['n5_snapshotReady']
