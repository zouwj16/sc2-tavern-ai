from pathlib import Path
from sc2shop.galaxy import Program,VM


def machine(tmp_path):
    code='''fixed[1359] n5_features;int[59] n5_templates;int[7][241] n5_counts;
int[20] n5_menuUnits;bool[88] n4_mask;fixed[88] n4_logits;
int n4_selected;int n4_count;bool n4_failed;bool n4_cancelled;bool ended;
int reset_partial;
bool N4VersionEnded() { return ended; }
void N5ResetCaches() { reset_partial+=1; }
'''+Path('scripts/map_policy/entity/result_cache.galaxy.in').read_text('utf8')
    p=tmp_path/'result.galaxy';p.write_text(code,'utf8');vm=VM(Program(p),None)
    g=vm.globals;g['n4_mask'][3]=True;g['n4_selected']=3;g['n4_logits'][3]=1.25;g['n4_count']=4
    vm.call('N5ResultStore');return vm,g


def test_every_input_group_boundaries_mask_and_order(tmp_path):
    vm,g=machine(tmp_path);assert vm.call('N5ResultFetch')
    for name,indices in [('n5_features',[0,1,338,339,389,390,1054,1055,1134,1135,1358]),
        ('n5_templates',[0,13,14,20,21,30,31,32,58]),('n5_menuUnits',[0,1,18,19])]:
        for i in indices:
            g[name][i]=1;assert not vm.call('N5ResultFetch'),(name,i)
            g[name][i]=0;assert vm.call('N5ResultFetch')
    for row in range(7):
        for col in (0,1,120,240):
            g['n5_counts'][row][col]=1;assert not vm.call('N5ResultFetch')
            g['n5_counts'][row][col]=0;assert vm.call('N5ResultFetch')
    for i in range(88):
        old=g['n4_mask'][i];g['n4_mask'][i]=not old
        assert not vm.call('N5ResultFetch')
        g['n4_mask'][i]=old
    g['n5_templates'][31]=76;g['n5_templates'][32]=154;vm.call('N5ResultStore')
    g['n5_templates'][31]=154;g['n5_templates'][32]=76
    assert not vm.call('N5ResultFetch')


def test_restore_outputs_eviction_reset_and_weight_reload(tmp_path):
    vm,g=machine(tmp_path);g['n4_logits'][3]=-9;g['n4_selected']=-1;g['n4_count']=0
    assert vm.call('N5ResultFetch') and g['n4_logits'][3]==1.25 and g['n4_selected']==3 and g['n4_count']==4
    g['n5_features'][0]=1;vm.call('N5ResultStore')
    g['n5_features'][0]=0;assert not vm.call('N5ResultFetch')
    g['n5_features'][0]=1;assert vm.call('N5ResultFetch')
    vm.call('N5InvalidateModel');assert g['reset_partial']==1 and g['n5_modelEpoch']==1
    assert not vm.call('N5ResultFetch')
    # An in-flight forward from the previous weight generation cannot publish.
    vm.call('N5ResultStore');assert not vm.call('N5ResultFetch')
    g['n5_resultStartedEpoch']=1;vm.call('N5ResultStore');assert vm.call('N5ResultFetch')
    vm.call('N5ResetResults');assert not vm.call('N5ResultFetch')


def test_cancel_failure_disabled_and_illegal_output_never_publish(tmp_path):
    vm,g=machine(tmp_path)
    for flag in ('n4_failed','n4_cancelled','ended'):
        vm.call('N5ResetResults');g[flag]=True;vm.call('N5ResultStore')
        assert not vm.call('N5ResultFetch')
        g[flag]=False;g['n4_cancelled']=False;assert not vm.call('N5ResultFetch')
    g['n4_selected']=7;vm.call('N5ResultStore');assert not vm.call('N5ResultFetch')
    g['n4_selected']=3;g['n5_resultEnabled']=False;vm.call('N5ResultStore')
    g['n5_resultEnabled']=True;assert not vm.call('N5ResultFetch')
