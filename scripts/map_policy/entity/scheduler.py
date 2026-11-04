"""Reset the shared neural work budget on actual simulation-frame changes."""
from ..v4.adapters.source import function_body


def frame_aware(source):
    if 'n5_creditTime' in source:
        raise ValueError('Frame-aware scheduling already applied')
    start, end, body = function_body(source, 'N4Run')
    old = 'if (n4_credit+credits > 400000) { Wait(0.0625,c_timeGame); n4_credit = 0; }'
    if body.count(old) != 1:
        raise ValueError('Unexpected scheduling budget or wait interval')
    body = body.replace('int before = n4_completed;',
                        'int before = n4_completed;\n    fixed currentTime;')
    body = body.replace(old, '''currentTime = GameGetMissionTime();
    if (currentTime != n5_creditTime) { n4_credit = 0; n5_creditTime = currentTime; }
    if (n4_credit+credits > 400000) {
        Wait(0.0625,c_timeGame); n4_credit = 0; n5_creditTime = GameGetMissionTime();
    }''')
    return 'fixed n5_creditTime = -1.0;\n'+source[:start]+body+source[end:]


def alive_aware(source):
    """Scale per-AI compute and dispatch by (alive + 1) / alive."""
    if 'void N5RefreshAIPacing () {' in source:return source
    start,end,body=function_body(source,'N4Run')
    needle='n4_credit+credits > c_sc2nnFrameComputeBudget'
    if body.count(needle)!=1:raise ValueError('Expected configured production frame budget')
    source=source[:start]+body.replace(needle,'n4_credit+credits > N5AIFrameBudget()',1)+source[end:]
    start,end,body=function_body(source,'N4Watch')
    needle='    n4_ticks += 1;'
    if body.count(needle)!=1:raise ValueError('Expected one watch clock')
    body=body.replace(needle,needle+'\n    N5RefreshAIPacing();',1)
    needle='if (!n4_busy && n4_ready && n4_healthy) {'
    if body.count(needle)!=1:raise ValueError('Expected one live dispatch gate')
    body=body.replace(needle,'if (!n4_busy && n4_ready && n4_healthy && N5AIDispatchReady()) {',1)
    needle='                n4_owner = player; n4_busy = true; n4_startedTick = n4_ticks;'
    if body.count(needle)!=1:raise ValueError('Expected one round-robin dispatch')
    body=body.replace(needle,'                n5_dispatchCredit-=n5_referenceAIs;\n'+needle,1)
    source=source[:start]+body+source[end:]
    start,end,body=function_body(source,'N4Telemetry')
    needle='    int player = 1;'
    if body.count(needle)!=1:raise ValueError('Expected telemetry declarations')
    body=body.replace(needle,needle+'''
    BankValueSetFromInt(n4_bank,"pacing","alive_ai",n5_aliveAIs);
    BankValueSetFromInt(n4_bank,"pacing","reference_ai",n5_referenceAIs);
    BankValueSetFromInt(n4_bank,"pacing","frame_budget",N5AIFrameBudget());''',1)
    source=source[:start]+body+source[end:]
    declarations='''// Scale only the live neural controllers; human and observer seats never count.
int n5_aliveAIs;
int n5_referenceAIs;
int n5_dispatchCredit;
void N5RefreshAIPacing ();
int N5AIFrameBudget ();
bool N5AIDispatchReady ();
'''
    helpers='''
void N5RefreshAIPacing () {
    int player=1;
    int alive=0;
    while(player<=16) {
        if(n4_owned[player] && !n4_blocked[player]
            && PlayerGroupHasPlayer(gv_e5AD98E6B4BBE78EA9E5AEB6E7BB84,player)) { alive+=1; }
        player+=1;
    }
    n5_aliveAIs=alive;
    if(alive>n5_referenceAIs) { n5_referenceAIs=alive; }
    if(alive>0) {
        // Carry fractional dispatch slots; do not round every interval up to a timer tick.
        n5_dispatchCredit+=alive+1;
        if(n5_dispatchCredit>n5_referenceAIs+alive) { n5_dispatchCredit=n5_referenceAIs+alive; }
    } else { n5_dispatchCredit=0; }
}
int N5AIFrameBudget () {
    // Direct numerical fixtures have no controller seats; retain their configured budget.
    if(n5_aliveAIs<1 || n5_referenceAIs<1) { return c_sc2nnFrameComputeBudget; }
    return c_sc2nnFrameComputeBudget*(n5_aliveAIs+1)/n5_referenceAIs;
}
bool N5AIDispatchReady () {
    // This also covers result-cache hits and single-legal-action decisions.
    return n5_aliveAIs>0 && n5_dispatchCredit>=n5_referenceAIs;
}
'''
    return declarations+source+helpers
