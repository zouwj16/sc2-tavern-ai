import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available(), 'Resident evaluation requires CUDA/JAX')
class ResidentEvaluationTest(unittest.TestCase):
    def test_evaluation_uses_live_gpu_parameters_without_host_or_disk_weight_exchange(self):
        import jax
        from sc2shop.gpu.jax_training import forward
        from sc2shop.gpu.structured_policy import make_policy
        from sc2shop.gpu.resident_evaluation import ResidentEvaluator
        from sc2shop.launching.gpu import training_profile
        root = Path(os.environ.get('SC2_TEST_SOURCE', Path(__file__).resolve().parents[1]))
        profile = training_profile(json.loads((root/'configs/training/ppo_specialist.json').read_text('utf8')))
        profile['gpu_observation_encoding']='rich-countdense-menu-roles-rewards-heroes63'
        torch.set_num_threads(1)
        # Same architecture as models/student.pt, at a smaller FFN width.
        model = make_policy(1378,244,256,'entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-2',128,65,
                            ffn_width=32,policy_units=244).cuda()
        params = {k:jax.dlpack.from_dlpack(v.detach()) for k,v in model.state_dict().items()}
        learner = SimpleNamespace(params=params,predict=jax.jit(forward))
        metadata = dict(update=3,steps=100,training_seconds=20.,architecture={})
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'run';folder.mkdir()
            config=dict(environment=profile,evaluation_episodes=2,seed=20261030,learner_gpu='test-owned-gpu')
            evaluator=ResidentEvaluator(folder,Path(temp),config,learner)
            before={k:v for k,v in params.items()}
            rng=torch.cuda.get_rng_state().clone()
            copies=[];histograms=[];original_cpu=torch.Tensor.cpu
            def checked_cpu(tensor,*args,**kwargs):
                if tensor.is_cuda and tensor.numel()>8:
                    # Completed reports and the final per-episode unit histogram are the only summaries.
                    histogram=(2,max(evaluator.full.inspector.units)+1)
                    if tuple(tensor.shape)==histogram and tensor.dtype==torch.int32:histograms.append(histogram)
                    else:
                        self.assertEqual(tensor.data_ptr(),evaluator.full.reports.data_ptr(), 'Only completed report summaries may cross to the host')
                        copies.append(tuple(tensor.shape))
                return original_cpu(tensor,*args,**kwargs)
            with patch.object(torch.Tensor,'cpu',checked_cpu), patch.object(torch,'save',side_effect=AssertionError('No checkpoint relay')), patch.object(torch,'load',side_effect=AssertionError('No checkpoint relay')):
                self.assertTrue(evaluator.evaluate(params,metadata))
                evaluator.evaluate(evaluator.best_params,evaluator.best_metadata,'final','best')
            self.assertIs(evaluator.best_params,params)
            self.assertTrue(all(params[k] is value and next(iter(value.devices())).platform=='gpu' for k,value in before.items()))
            self.assertTrue(torch.equal(rng,torch.cuda.get_rng_state()))
            self.assertEqual(copies,[(2,16,56),(2,16,56)])
            self.assertEqual(len(histograms),2)
            status=json.loads((folder/'evaluation_status.json').read_text())
            self.assertEqual(status['resources']['execution'],'in-process')
            self.assertEqual(status['resources']['parameter_transport'],'resident-gpu')
            self.assertFalse((folder/'evaluation-pending.pt').exists())


if __name__=='__main__':unittest.main()
