"""The preparation hook must run after every dispatch and before receiving."""
import unittest
from unittest.mock import patch
from sc2shop.rl.sampling.vector import VectorEnv


class PipelineDispatchTests(unittest.TestCase):
    def test_preparation_overlaps_dispatched_workers(self):
        events=[]
        class Pipe:
            def __init__(self,owner): self.owner=owner
            def send(self,message): events.append(('send',self.owner))
            def recv(self):
                events.append(('receive',self.owner))
                return None,'ok',[(self.owner,self.owner+10)]
        vector=VectorEnv.__new__(VectorEnv)
        vector.worker_count=vector.count=2
        vector.pipes=[Pipe(0),Pipe(1)]
        vector.parallel=True;vector.pending=set();vector.timeout=1
        vector.config={'backend':'native'}
        with patch('sc2shop.rl.sampling.vector.wait',side_effect=lambda pipes,timeout:pipes):
            result=vector.call('step',[1,2],during_step=lambda:events.append(('prepare',None)))
        self.assertEqual(result,[10,11])
        self.assertEqual(events,[('send',0),('send',1),('prepare',None),('receive',0),('receive',1)])


if __name__=='__main__':unittest.main()
