"""Budget persists within a frame, resets across frames, preserves cancellation."""
from sc2shop.galaxy import Program, VM
from scripts.map_policy.entity.scheduler import frame_aware


def machine(tmp_path):
    # The current map's 400000-credit function, including version guards.
    code = '''int n4_completed;int n4_credit;int n4_job;int n4_worker;
bool n4_cancelled;bool n4_failed;int c_timeGame;
bool N4VersionEnded () { return false; }
void N4Fail (string why) { n4_failed=true; }
void N4Run (int job, int credits) {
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
    path = tmp_path/'scheduler.galaxy'
    path.write_text(frame_aware(code),encoding='utf8')
    vm = VM(Program(path),None)
    state = dict(time=0., waits=[], ended=False)
    def wait(seconds, kind):
        state['waits'].append(seconds)
        state['time'] += seconds
    def execute(*args):
        vm.globals['n4_completed'] += 1
    vm.overrides.update(GameGetMissionTime=lambda:state['time'], Wait=wait,
                        TriggerExecute=execute,N4VersionEnded=lambda:state['ended'])
    return vm,state


def test_shared_budget_frame_change_and_explicit_wait(tmp_path):
    vm,state = machine(tmp_path)
    vm.call('N4Run',1,250000)
    vm.call('N4Run',2,150000)
    assert not state['waits'] and vm.globals['n4_credit']==400000
    vm.call('N4Run',1,1)
    assert state['waits']==[0.0625] and vm.globals['n4_credit']==1
    vm.call('N4Run',1,300000)
    state['time'] += 0.0625
    vm.call('N4Run',1,300000)
    assert state['waits']==[0.0625] and vm.globals['n4_credit']==300000
    assert vm.globals['n4_completed']==5


def test_cancel_at_entry_or_during_wait_and_aborted_worker(tmp_path):
    vm,state = machine(tmp_path)
    state['ended']=True
    vm.call('N4Run',1,10)
    assert vm.globals['n4_cancelled'] and vm.globals['n4_completed']==0
    vm,state = machine(tmp_path)
    vm.call('N4Run',1,400000)
    vm.overrides['Wait']=lambda *args:state.update(ended=True)
    vm.call('N4Run',1,1)
    assert vm.globals['n4_cancelled'] and vm.globals['n4_completed']==1
    vm,state = machine(tmp_path)
    vm.overrides['TriggerExecute']=lambda *args:None
    vm.call('N4Run',1,1)
    assert vm.globals['n4_failed']
