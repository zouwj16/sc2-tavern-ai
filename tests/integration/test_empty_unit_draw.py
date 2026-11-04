import unittest
from sc2shop.rl.environment import TrainingEnv


class EmptyUnitDrawTests(unittest.TestCase):
    def test_empty_and_valid_draws_preserve_randomness(self):
        env = TrainingEnv(); env.reset(seed=17); r = env.runtime
        template = r.get('gv_所有卡牌模板')[1]
        unit = template[r.name('lv_unitType')][1]
        template[r.name('lv_unitType')][1] = 'Part'
        template[r.name('lv_units')] = 1
        before = r.host.rng.getstate()
        self.assertIsNone(r.call('gf_卡牌模板内随机非特殊单位类型', 1, False, 0, False, 0))
        self.assertEqual(r.host.rng.getstate(), before)
        template[r.name('lv_unitType')][1] = unit
        name = r.name('gf_卡牌模板内随机非特殊单位类型'); patched = r.vm.body_overrides[name]
        for seed in range(10):
            r.host.rng.seed(seed)
            actual = r.call('gf_卡牌模板内随机非特殊单位类型', 1, False, 0, False, 0)
            actual_rng = r.host.rng.getstate()
            r.host.rng.seed(seed); del r.vm.body_overrides[name]
            try: expected = r.call('gf_卡牌模板内随机非特殊单位类型', 1, False, 0, False, 0)
            finally: r.vm.body_overrides[name] = patched
            self.assertEqual(actual, expected); self.assertEqual(actual_rng, r.host.rng.getstate())

    def test_reported_copy_center_purchase_completes(self):
        env = TrainingEnv(); obs, _ = env.reset(seed=1095)
        actions = [14, 41, 0, 5, 0, 2, 27, 97, 0, 2, 0, 5, 1, 7, 0, 2, 28, 98,
                   0, 7, 36, 6, 12, 41, 29, 96, 0, 16, 13, 47, 25, 48, 4, 40, 3, 0,
                   14, 47, 16, 47, 15, 47, 12, 26, 32, 95, 47, 5, 39, 0, 0, 12, 28,
                   97, 15, 25, 16, 0, 43, 34, 14, 13, 15, 0, 1, 48, 8, 95, 6, 20, 3,
                   29, 98, 45, 13, 20, 95, 46, 26, 4, 26, 24, 41, 2, 42, 0, 14, 49,
                   15, 48, 26, 13, 20, 4, 38, 43, 40, 24, 0]
        for action in actions: obs, _, _, _, _ = env.step(action)
        self.assertTrue(obs['mask'][6])
        obs, _, done, _, _ = env.step(6)
        for _ in range(200):
            if done: break
            legal = [i for i, allowed in enumerate(obs['mask']) if allowed]
            action = 0 if obs['mask'][0] else legal[0]
            obs, _, done, _, _ = env.step(action)
        self.assertTrue(done)
