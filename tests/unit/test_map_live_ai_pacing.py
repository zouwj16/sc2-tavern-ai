"""Execute the generated Galaxy scheduler, including cache-hit dispatches."""
import os
from pathlib import Path

from sc2shop.galaxy import Program, VM
from scripts.map_policy.entity.scheduler import alive_aware,frame_aware
from scripts.map_policy.v4.adapters.source import function_body
from scripts.map_policy.entity.source_check import declared_calls


PREFIX='''const int c_sc2nnFrameComputeBudget=400000;
int n4_completed;int n4_credit;int n4_job;int n4_worker=1;int n4_decisionTrigger=2;
int c_timeGame;int n4_bank;int n4_owner;int n4_ticks;int n4_startedTick;
int n4_nextPlayer=1;bool n4_ready=true;bool n4_healthy=true;
bool n4_cancelled;bool n4_failed;bool n4_busy;fixed n5_creditTime=-1.0;
bool[17] n4_owned;bool[17] n4_blocked;bool[17] n4_recovering;
int[17] n4_recoveryStarted;int[17] n4_lastRound;int[17] n4_turnActions;int[17] n4_staleAttempts;
int gv_e5AD98E6B4BBE78EA9E5AEB6E7BB84;
'''
RUN='''void N4Run (int job, int credits) {
    int before = n4_completed;
    if (N4VersionEnded()) { n4_cancelled = true; return; }
    if (n4_failed || n4_cancelled) { return; }
    if (n4_credit+credits > 400000) { Wait(0.0625,c_timeGame); n4_credit = 0; }
    if (N4VersionEnded()) { n4_cancelled = true; return; }
    if (n4_failed || n4_cancelled) { return; }
    n4_credit += credits; n4_job = job;
    TriggerExecute(n4_worker,false,true);
    if (n4_completed != before+1) { N4Fail("computation aborted"); }
}
'''


def machine(tmp_path):
    delivered=os.environ.get('SC2_PACING_SOURCE')
    if delivered:
        source=Path(delivered).read_text('utf8')
    else:
        bridge=(Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/bridge.galaxy.in').read_text('utf8')
        watch=function_body(bridge,'N4Watch')[2]
        source=frame_aware(PREFIX.replace('fixed n5_creditTime=-1.0;','')+RUN+watch+'\nvoid N4Telemetry () {\n    int player = 1;\n}\n')
        source=source.replace('n4_credit+credits > 400000','n4_credit+credits > c_sc2nnFrameComputeBudget')
        source=alive_aware(source)
    assert alive_aware(source)==source
    functions=('N4Run','N4Watch','N5RefreshAIPacing','N5AIFrameBudget','N5AIDispatchReady')
    declarations='void N5RefreshAIPacing ();\nint N5AIFrameBudget ();\nbool N5AIDispatchReady ();\n'
    declared_calls(declarations+'\n'.join(function_body(source,name)[2] for name in functions))
    code=PREFIX+'''int n5_aliveAIs;int n5_referenceAIs;int n5_dispatchCredit;
'''+ '\n'.join(function_body(source,name)[2] for name in functions)
    path=tmp_path/'live-pacing.galaxy';path.write_text(code,'utf8')
    vm=VM(Program(path),None);g=vm.globals
    state=dict(time=0.,ended=False,alive=set(range(1,9)),shopping=set(range(1,9)),actions=[],waits=[])
    for i in range(1,9):g['n4_owned'][i]=True
    def execute(trigger,*args):
        if trigger==1:g['n4_completed']+=1
        else:state['actions'].append(g['n4_owner']);g['n4_busy']=False
    def wait(seconds,*args):state['waits'].append(seconds);state['time']+=seconds
    vm.overrides.update(GameGetMissionTime=lambda:state['time'],N4VersionEnded=lambda:state['ended'],
        PlayerGroupHasPlayer=lambda group,player:player in state['alive'],N4VersionRound=lambda:1,
        N4VersionShopping=lambda player:player in state['shopping'] and player in state['alive'],N4HeaderRefresh=lambda:None,
        N4Telemetry=lambda:None,TriggerExecute=execute,Wait=wait,
        N4Fail=lambda why:g.__setitem__('n4_failed',True))
    return vm,state


def test_budget_uses_n_plus_one_over_n(tmp_path):
    vm,state=machine(tmp_path)
    vm.call('N5RefreshAIPacing')
    for n,expected in ((8,450000),(7,400000),(4,250000),(2,150000),(1,100000)):
        state['alive']=set(range(1,n+1));vm.call('N5RefreshAIPacing')
        assert vm.call('N5AIFrameBudget')==expected
        assert vm.globals['n5_referenceAIs']==8
        assert expected/n==50000*(n+1)/n


def test_cache_hit_dispatch_rate_at_four_two_one_ai(tmp_path):
    counts={}
    for n in (8,4,2,1):
        vm,state=machine(tmp_path);vm.call('N5RefreshAIPacing')
        state['alive']=set(range(1,n+1));vm.globals['n5_dispatchCredit']=0
        for _ in range(160):
            state['time']+=.25;vm.call('N4Watch',False,True)
        per_seat=[state['actions'].count(i) for i in range(1,n+1)]
        assert len(set(per_seat))==1
        counts[n]=per_seat[0]
    assert counts=={8:20,4:25,2:30,1:40}


def test_count_only_live_owned_ai_and_keep_prepared_seats(tmp_path):
    vm,state=machine(tmp_path)
    state['alive'].update((9,10)) # Human and observer: neither owned by the model.
    state['shopping']={1} # Prepared controllers still count while alive.
    vm.call('N5RefreshAIPacing');assert vm.globals['n5_aliveAIs']==8
    state['alive'].remove(8);vm.globals['n4_blocked'][7]=True
    vm.call('N5RefreshAIPacing')
    assert vm.globals['n5_aliveAIs']==6 and vm.globals['n5_referenceAIs']==8
    state['alive']=set();vm.call('N5RefreshAIPacing')
    assert not vm.call('N5AIDispatchReady') and vm.globals['n5_dispatchCredit']==0
    assert vm.call('N5AIFrameBudget')==400000


def test_single_ai_opening_and_additional_takeover(tmp_path):
    vm,state=machine(tmp_path);state['alive']={1};vm.call('N5RefreshAIPacing')
    assert vm.globals['n5_referenceAIs']==1
    assert vm.call('N5AIFrameBudget')==800000
    state['alive']={1,2,3,4};vm.call('N5RefreshAIPacing')
    assert vm.globals['n5_referenceAIs']==4 and vm.call('N5AIFrameBudget')==500000
    state['alive']={1};vm.call('N5RefreshAIPacing')
    assert vm.call('N5AIFrameBudget')==200000


def test_scaled_compute_wait_and_cancellation(tmp_path):
    vm,state=machine(tmp_path);vm.call('N5RefreshAIPacing')
    state['alive']={1};vm.call('N5RefreshAIPacing')
    for _ in range(2):vm.call('N4Run',1,40000)
    assert not state['waits']
    vm.call('N4Run',1,40000)
    assert state['waits']==[.0625] and vm.globals['n4_completed']==3
    vm.call('N4Run',1,60000)
    vm.overrides['Wait']=lambda *args:state.update(ended=True)
    vm.call('N4Run',1,1)
    assert vm.globals['n4_cancelled'] and vm.globals['n4_completed']==4
