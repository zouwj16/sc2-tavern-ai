"""One shared worker must preserve its original error until parent shutdown."""
import json
from pathlib import Path
import tempfile
import time
import unittest

from sc2shop.rl.sampling.vector import VectorEnv, WorkerFailure


class WorkerFailureTests(unittest.TestCase):
    def test_shared_worker_error_survives_another_environment_send(self):
        with tempfile.TemporaryDirectory() as folder:
            with VectorEnv(2,dict(max_steps=1),seed=17,workers=1,failure_dir=folder) as vector:
                vector.call('reset')
                # Exercise the low-level failure transport, not an async sampling API.
                vector.pipes[0].send((0,'step',0))
                vector.pending.add(0)
                self.assertTrue(vector.pipes[0].poll(30))
                # Reproduce the race: error is queued while the parent sends
                # an action for another logical environment on the same pipe.
                time.sleep(.2)
                vector.pipes[0].send((1,'step',0))
                vector.pending.add(1)
                with self.assertRaises(WorkerFailure) as caught:
                    vector._receive_ready()
                self.assertIn('exceeded max_steps',str(caught.exception))
                self.assertEqual(caught.exception.payload['environment'],0)
                self.assertEqual(caught.exception.payload['replay']['actions'],[])
                artifact=json.loads((Path(folder)/'env_0.json').read_text(encoding='utf8'))
                self.assertEqual(artifact['config'],{'max_steps':1})
                self.assertEqual(artifact['failed_command'],['step',0])
                self.assertIn('exceeded max_steps',artifact['traceback'])


if __name__=='__main__': unittest.main()
