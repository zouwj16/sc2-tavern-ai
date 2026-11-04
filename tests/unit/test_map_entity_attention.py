"""Exact integer attention reductions in the Galaxy source interpreter."""
from pathlib import Path
import math
import pytest
from sc2shop.galaxy import Program,VM
from scripts.map_policy.v4.adapters.source import function_body


def test_uniform_attention_and_signed_q12_products(tmp_path):
    template=Path('scripts/map_policy/entity/attention.galaxy.in').read_text('utf8')
    legacy=Path('scripts/map_policy/v4/runtime.galaxy.in').read_text('utf8')
    code='''int[32][384] n5_qkv;
fixed[32] n5_attentionScores;int[32] n5_attentionWeights;
int[4] n5_queryChunk;int[4] n5_valueChunk;
bool[32] n5_keyPresent;
int n4_count;int n4_row;int n4_head;bool n4_failed;
fixed[2][32000] n4_work;
void N4Fail (string reason) { n4_failed=true; }
fixed N4Exp (fixed x) { return 1.0; }
'''
    code+='\n'.join(function_body(legacy,name)[2] for name in ('N4FromRaw','N4Raw','N4Finish'))
    code+='\n'+'\n'.join(function_body(template,name)[2] for name in ('N5PrepareAttention','N5QueryDot','N5ValueDot','N5Attention'))
    path=tmp_path/'attention.galaxy';path.write_text(code,encoding='utf8')
    vm=VM(Program(path),None);vm.overrides.update(IntToFixed=float,FixedToInt=int,MaxF=max,MaxI=max,MinI=min,AbsI=abs)
    g=vm.globals;g['n4_count']=2;g['n4_row']=0
    g['n5_keyPresent'][0]=True;g['n5_keyPresent'][1]=True
    for head in range(4):
        g['n4_head']=head
        for column in range(32):
            g['n5_qkv'][0][256+head*32+column]=(column-16)*4096
            g['n5_qkv'][1][256+head*32+column]=(column+2)*4096
        vm.call('N5PrepareAttention');vm.call('N5Attention')
        assert not g['n4_failed']
        for column in range(32):assert g['n4_work'][0][head*32+column]==column-7
    for x,w in ((500001,12001),(-500001,12001),(77777,-30001),(-77777,-30001)):
        g['n5_qkv'][0][0]=x;g['n5_qkv'][1][128]=w
        vm.call('N5PrepareAttention')
        expected=math.floor((x*w)/4096+0.5)/4096
        assert vm.call('N5QueryDot',0,1,0)==pytest.approx(expected)
    # Both safe batching and high-amplitude split arithmetic round identically.
    import random
    rng=random.Random(20261028)
    g['n4_count']=32
    for magnitude in (100,8000,16000,23000,32000,500001):
        for row in range(32):
            for column in range(384):g['n5_qkv'][row][column]=rng.randint(-magnitude,magnitude)
            g['n5_attentionWeights'][row]=rng.randint(-1,4096)
        vm.call('N5PrepareAttention')
        for head in range(4):
            col=head*32
            numerator=sum(g['n5_qkv'][0][col+i]*g['n5_qkv'][1][128+col+i] for i in range(32))
            def rounded(n):
                q,r=divmod(n,4096)
                return (q+int(r>2048 or r==2048 and q>=0))/4096
            assert vm.call('N5QueryDot',0,1,col)==pytest.approx(rounded(numerator))
            numerator=sum(g['n5_qkv'][row][256+col]*g['n5_attentionWeights'][row] for row in range(32))
            assert vm.call('N5ValueDot',256+col)==pytest.approx(rounded(numerator))
