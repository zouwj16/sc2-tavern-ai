"""Execute the actual Galaxy partial-dot kernel against an independent oracle."""
from pathlib import Path
import random
import re
import tempfile
import unittest

from sc2shop.galaxy import Program, VM


class ActionProjectionArithmetic(unittest.TestCase):
    def test_four_unrounded_parts_equal_full_dot_and_wide_integer_oracle(self):
        source=(Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/runtime.galaxy.in').read_text('utf8')
        functions=[]
        for name in ('N4Finish','N4DotParts'):
            match=re.search(r'^(?:int|void) '+name+r' \([^\n]+\) \{',source,re.M)
            self.assertIsNotNone(match)
            functions.append(source[match.start():source.index('\n}',match.end())+2])
        preamble='int[2][4096] n4_weights; int[884] n4_input; int n4_inputMaximum; int n4_chunk; int n4_dotWhole; int n4_dotRemainder;\n'
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'arithmetic.galaxy'
            path.write_text(preamble+'\n'.join(functions),'utf8')
            vm=VM(Program(path),None)
        vm.overrides['MinI']=min
        g=vm.globals
        rng=random.Random(20261018)
        cases=[]
        for _ in range(96):
            weight_bound=rng.choice((1,127,4096,32768))
            input_bound=rng.choice((2048,65535,65536,524287))
            cases.append(([rng.randint(-weight_bound,weight_bound) for _ in range(544)],
                          [rng.randint(-input_bound,input_bound) for _ in range(544)],rng.randint(-32768,32767),rng.randrange(4096)))
        for sign in (-1,1):
            # Separately rounding the two quarter-unit terms would fail here.
            weights=[1]+[0]*175+[1]+[0]*367
            inputs=[sign*1024]+[0]*175+[sign*1024]+[0]*367
            for bias in (-3,0,3):cases.append((weights,inputs,bias,4095))
        for value in (-524287,-65536,-65535,65535,65536,524287):
            cases.append(([32768 if i%2 else -32768 for i in range(544)],[value]*544,0,4095))
        for weights,inputs,bias,offset in cases:
            with self.subTest(offset=offset,maximum=max(map(abs,inputs)),bias=bias):
                for i,value in enumerate(weights):g['n4_weights'][(offset+i)//4096][(offset+i)%4096]=value
                def dot(start,count,bias):
                    values=inputs[start:start+count]
                    for i,value in enumerate(values):g['n4_input'][i]=value
                    maximum=max(map(abs,values))
                    g['n4_inputMaximum']=maximum
                    g['n4_chunk']=max(1,2147480000//max(1,max(map(abs,weights)))//max(1,maximum))
                    vm.call('N4DotParts',offset+start,count,bias)
                    for key in ('n4_dotWhole','n4_dotRemainder'):
                        self.assertTrue(-2**31<=g[key]<2**31)
                    return g['n4_dotWhole'],g['n4_dotRemainder']
                whole,remainder=dot(0,544,bias)
                full=vm.call('N4Finish',whole,remainder)
                whole,remainder=bias,0
                for start,count in ((0,176),(176,176),(352,176),(528,16)):
                    q,r=dot(start,count,0)
                    whole+=q;remainder+=r
                split=vm.call('N4Finish',whole,remainder)
                exact=sum(w*x for w,x in zip(weights,inputs))+bias*4096
                expected=(exact+2048)//4096 if exact>=0 else -((-exact+2048)//4096)
                self.assertEqual((split,full),(expected,expected))


if __name__=='__main__':unittest.main()
