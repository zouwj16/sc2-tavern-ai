"""Actual Galaxy value-dot batching versus a wide-integer rounding oracle."""
from pathlib import Path
import random
import re
import tempfile
import unittest

from sc2shop.galaxy import Program,VM


class AttentionArithmetic(unittest.TestCase):
    def test_engine_weight_anomalies_fail_before_any_value_dot(self):
        source=(Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/runtime.galaxy.in').read_text('utf8')
        start=source.index('void N4Attention () {')
        end=source.index('\n}',start)+2
        declarations='''
int n4_row; int n4_head; int n4_count; int n4_layer;
int[59] n4_original; int[59] n4_classes; bool[59] n4_keys;
int[53] n4_links; int[53] n4_ids;
fixed[59] n4_scores; fixed[59] n4_prob; int[59] n4_probRaw;
fixed[2][32000] n4_work;
'''
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'weight-guard.galaxy'
            path.write_text(declarations+source[start:end],'utf8')
            program=Program(path)
        for weights,reason in (((4096,-23),None),((4096,4097),'attention weight range'),
                               ((4096,-4097),'attention weight range'),((0,0),'attention normalization')):
            with self.subTest(weights=weights):
                vm=VM(program,None);failures=[];dots=[];values=iter(weights)
                vm.overrides.update(MaxF=max,AbsI=abs,N4QueryDot=lambda *args:0,
                    N4BlockOffset=lambda *args:0,N4Weight=lambda *args:0,
                    N4Raw=lambda value:int(value*4096),N4Exp=lambda value:next(values)/4096.,
                    N4Fail=failures.append,N4ValueDot=lambda column:dots.append(column) or 0.)
                vm.globals['n4_count']=2
                for key in (0,1):vm.globals['n4_keys'][key]=True
                vm.call('N4Attention')
                self.assertEqual(failures,[] if reason is None else [reason])
                self.assertEqual(len(dots),44 if reason is None else 0)
                if reason is None:self.assertEqual(vm.globals['n4_probRaw'][1],-23)

    def test_batches_preserve_signed_rounding_and_stay_in_int32(self):
        source=(Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/runtime.galaxy.in').read_text('utf8')
        functions=[]
        for name in ('N4FromRaw','N4Finish','N4ValueDot'):
            match=re.search(r'^(?:fixed|int) '+name+r' \([^\n]*\) \{',source,re.M)
            self.assertIsNotNone(match)
            end=source.index('}',match.end())+1 if name=='N4FromRaw' else source.index('\n}',match.end())+2
            functions.append(source[match.start():end])
        preamble='int[59] n4_probRaw; int[59][528] n4_qkv; int[4] n4_valueChunk; int n4_count; int n4_head;\n'
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'value.galaxy';path.write_text(preamble+'\n'.join(functions),'utf8')
            vm=VM(Program(path),None)
        vm.overrides.update(MinI=min,MaxI=max,IntToFixed=float)
        rng=random.Random(20261019);cases=[]
        for _ in range(256):
            count=rng.randint(1,59);bound=rng.choice((1,127,4096,32768,131072,524287))
            values=[rng.randint(-bound,bound) for _ in range(count)]
            probabilities=[rng.randint(-4096,4096) for _ in values]
            cases.append((probabilities,values,bound))
        for sign in (-1,1):
            cases += [([1,1],[sign*1024]*2,1024),([4096]*59,[sign*524287]*59,524287),
                      ([4096]*59,[sign*524287*(-1 if i%2 else 1) for i in range(59)],524287)]
        cases.append(([4096]*59,[0]*59,0))
        cases.append(([4096]+[-1]*58,[524287]*59,524287))
        cases.append(([4096]+[-23]*58,[524287]*59,524287))
        for number,(probabilities,values,maximum) in enumerate(cases):
            with self.subTest(case=number,maximum=maximum):
                head=number%4;column=352+head*44+number%44
                chunk=max(1,524287//max(1,maximum));g=vm.globals
                g['n4_count']=len(values);g['n4_head']=head;g['n4_valueChunk'][head]=chunk
                for i,(weight,value) in enumerate(zip(probabilities,values)):
                    g['n4_probRaw'][i]=weight;g['n4_qkv'][i][column]=value
                for start in range(0,len(values),chunk):
                    subtotal=sum(p*v for p,v in zip(probabilities[start:start+chunk],values[start:start+chunk]))
                    self.assertLessEqual(abs(subtotal),2147480000)
                exact=sum(p*v for p,v in zip(probabilities,values))
                expected=(exact+2048)//4096 if exact>=0 else -((-exact+2048)//4096)
                self.assertEqual(round(vm.call('N4ValueDot',column)*4096),expected)
                # An uninitialized batch must safely use single-product sums.
                g['n4_valueChunk'][head]=0
                self.assertEqual(round(vm.call('N4ValueDot',column)*4096),expected)


if __name__=='__main__':unittest.main()
