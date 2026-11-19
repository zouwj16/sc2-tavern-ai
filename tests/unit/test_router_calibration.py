import unittest
from types import SimpleNamespace
import numpy as np
from sc2shop.gpu.router_calibration import target_shares,calibration_heroes,base_router,next_scales,acceptable,validate_pinned


class RouterCalibrationTest(unittest.TestCase):
    def test_neutral_interval_cannot_be_relaxed_by_global_tolerance(self):
        target=[.925/3]*3+[.075]
        for neutral in (.07,.075,.08):
            self.assertTrue(acceptable([(1-neutral)/3]*3+[neutral],target,.02,[.07,.08]))
        for neutral in (.065,.06999,.08001,.085,.0965):
            self.assertFalse(acceptable([(1-neutral)/3]*3+[neutral],target,.02,[.07,.08]))
        for bounds in ([.08,.07],[float('nan'),.08],[.07],[-.01,.08]):
            with self.assertRaises(ValueError):acceptable(target,target,.02,bounds)

    def test_independent_confirmation_must_pass_the_neutral_interval(self):
        import torch
        from sc2shop.gpu.router_calibration import calibrate
        class Reference:
            models=list(range(4));teachers=[dict(sha256=str(i)) for i in range(4)]
            specialists={};scales=torch.ones(4)
            def reset(self,n):self.locked=torch.full((n,),-1)
        class Evaluation:
            device=SimpleNamespace(batch=len(calibration_heroes())*200)
            def __init__(self,patterns):self.patterns=iter(patterns)
            def run_device(self,cases,router):
                counts=next(self.patterns)
                pattern=torch.repeat_interleave(torch.arange(4),torch.tensor(counts))
                router.locked=pattern.repeat(len(calibration_heroes()))
                return [dict(objective=1.)]*self.device.batch,dict(total=0.)
        for invalid in ([63,62,62,13],[61,61,61,17]):
            good=[62,62,61,15]
            result=calibrate(Reference(),Evaluation([good,good]),Evaluation([invalid,good]),
                seed=12,target=[.925/3]*3+[.075],iterations=2,tolerance=.02,
                confirmation_tolerance=.02,neutral_share_range=[.07,.08])
            self.assertTrue(result['passed'])
            self.assertEqual(len(result['history']),2)
            self.assertEqual(result['confirmation_shares'][3],.075)

    def test_pinned_and_fixed_routers_cannot_bypass_the_neutral_interval(self):
        import tempfile
        from sc2shop.gpu.router_calibration import load_calibration
        from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
        teachers=[dict(sha256=str(i)) for i in range(4)];target=[.925/3]*3+[.075]
        measured=dict(passed=True,hero_pool=list(NAMES),excluded_heroes=[],teacher_sha256=['0','1','2','3'],
            lock_round=8,target=target,confirmation_shares=[.315,.31,.31,.065],confirmation_tolerance=.02)
        with self.assertRaises(ValueError):validate_pinned(measured,teachers,target,[.07,.08])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'independent calibration'):
                load_calibration(dict(fixed_router={'scales':[1.]*4},neutral_share_range=[.07,.08]),tmp)

    def test_ratios_accept_ten_percent_without_old_neutral_cap(self):
        np.testing.assert_allclose(target_shares([3,3,3,1]),[.3,.3,.3,.1])
        self.assertTrue(acceptable([.3,.3,.3,.1],[3,3,3,1],.01))
        self.assertFalse(acceptable([.4,.25,.25,.1],[3,3,3,1],.02))

    def test_invalid_targets(self):
        for values in ([1,1,1],[1,1,1,0],[1,1,1,float('nan')]):
            with self.assertRaises(ValueError):target_shares(values)

    def test_all_heroes_including_specialists_and_no_specialist_inference(self):
        from sc2shop.native.heroes import SUPPORTED_NAMES,IDS
        self.assertEqual(calibration_heroes(),[IDS[name] for name in SUPPORTED_NAMES])
        for hero in ['斯旺','蒙斯克','进化腔','泰凯斯']:self.assertIn(IDS[hero],calibration_heroes())
        reference=SimpleNamespace(models=list(range(7)),teachers=list(range(7)),specialists={17:5},scales=object())
        result=base_router(reference)
        self.assertEqual(result.models,[0,1,2,3]);self.assertEqual(result.specialists,{})
        self.assertEqual(reference.specialists,{17:5});self.assertIs(result.scales,reference.scales)

    def test_update_preserves_reference_scale_and_moves_underrepresented_teacher_up(self):
        result=next_scales([1,1,1,1],[.5,.2,.2,.1],[.3,.3,.3,.1],0)
        self.assertEqual(result[0],1);self.assertGreater(result[1],1);self.assertGreater(result[2],1)

    def test_pinned_result_binds_hero_population_teachers_target_and_confirmation(self):
        from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
        teachers=[dict(sha256=str(i)) for i in range(4)]
        good=dict(passed=True,hero_pool=list(NAMES),excluded_heroes=[],teacher_sha256=['0','1','2','3'],
            lock_round=8,target=[.3,.3,.3,.1],confirmation_shares=[.3,.3,.3,.1],confirmation_tolerance=.02)
        validate_pinned(good,teachers,[3,3,3,1])
        for changed in [dict(hero_pool=list(NAMES)[1:]),dict(teacher_sha256=['x']*4),dict(target=[1,1,1,1]),dict(passed=False),dict(confirmation_shares=[.4,.2,.3,.1])]:
            with self.assertRaises(ValueError):validate_pinned(dict(good,**changed),teachers,[3,3,3,1])

    def test_search_and_confirmation_use_all_heroes_and_disjoint_cases(self):
        import torch
        from sc2shop.gpu.router_calibration import calibrate
        class Reference:
            models=list(range(6));teachers=[dict(sha256=str(i)) for i in range(6)]
            specialists={17:4};scales=torch.ones(4)
            def reset(self,n):self.locked=torch.full((n,),-1)
        seen=[]
        class Evaluation:
            def __init__(self,n):self.device=SimpleNamespace(batch=n)
            def run_device(self,cases,router):
                self.assertions=(router.models==[0,1,2,3] and router.specialists=={})
                seen.append(cases)
                router.locked=torch.tensor([0,0,0,1,1,1,2,2,2,3]*(self.device.batch//10))
                return [dict(objective=1.)]*self.device.batch,dict(total=0.)
        search=Evaluation(len(calibration_heroes())*10);confirm=Evaluation(len(calibration_heroes())*20)
        result=calibrate(Reference(),search,confirm,seed=12,target=[3,3,3,1])
        self.assertTrue(result['passed']);self.assertEqual(result['student_updates'],0)
        self.assertTrue(search.assertions and confirm.assertions)
        self.assertFalse(set(seen[0][0])&set(seen[1][0]))
        self.assertEqual(set(seen[0][1]),set(calibration_heroes()))

    def test_recovery_reuses_own_confirmed_router_and_rejects_different_scales(self):
        import json,tempfile
        from pathlib import Path
        import torch
        from sc2shop.gpu.router_calibration import load_calibration
        from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
        config=dict(teachers=[dict(sha256=str(i)) for i in range(4)],router_target=[3,3,3,1])
        measured=dict(passed=True,hero_pool=list(NAMES),excluded_heroes=[],teacher_sha256=['0','1','2','3'],
            lock_round=8,target=[.3,.3,.3,.1],confirmation_shares=[.3,.3,.3,.1],confirmation_tolerance=.02,scales=[1.,.5,.75,1.])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'router.json';path.write_text(json.dumps(measured))
            # A NEW task never silently reuses an earlier file.
            self.assertIsNone(load_calibration(config,tmp))
            self.assertEqual(load_calibration(config,tmp,dict(router_scales=torch.tensor(measured['scales']))),measured)
            with self.assertRaisesRegex(ValueError,'scales differ'):
                load_calibration(config,tmp,dict(router_scales=torch.ones(4)))


if __name__=='__main__':unittest.main()
