"""Discard old actor internals without discarding bridge/callback state."""
from scripts.map_policy.entity.prune_legacy import prune


def test_preserve_callbacks_and_compiled_kernel_buffers():
    source='''int[20] n4_oldBuffer;
int[20] n4_work;
int[20] n4_input;
void N4Dead () { n4_oldBuffer[0]=1; }
void N4Worker () { n4_work[0]=1; }
void N4LoadBlock () { TriggerCreate("N4Worker"); }
void N5New () { N4LoadBlock(); }
'''
    result,report=prune(source,'void N4Compiled () { n4_input[0]=1; }')
    assert report['functions']==['N4Dead']
    assert report['globals']==['n4_oldBuffer']
    assert 'N4Worker ()' in result and 'n4_input;' in result and 'n4_work;' in result
