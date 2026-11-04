import unittest
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Card, Unit, Action
from sc2shop.native.snapshot_copy import clone_state
from tests.rule_data import requires_rule_data


class ReadCacheTests(unittest.TestCase):
    @requires_rule_data
    def test_direct_mutations_and_exception_do_not_reuse_scores(self):
        env=NativeTrainingEnv(observation_encoding='structured-v2');env.reset(17)
        card=Card.from_template(env.rules.templates[2],1)
        card.units=[Unit('Marine')];card.upgrades=[6];env.state.board[1]=card
        env.step(Action('freeze'))
        self.assertIsNone(env._read_power_cache)
        before=env.power();card.units.append(Unit('Marine'))
        self.assertAlmostEqual(env.power(),before*2)
        saved=env.get_state();observe=env.observe
        def fail():
            env.power()
            raise RuntimeError('injected observation failure')
        env.observe=fail
        with self.assertRaisesRegex(RuntimeError,'injected'):
            env.step(Action('freeze'))
        env.observe=observe
        self.assertEqual(env.get_state(),saved)
        self.assertIsNone(env._read_power_cache)
        self.assertIsNone(env._score_context)
        self.assertAlmostEqual(env.power(),before*2)

    def test_small_dict_clone_preserves_aliases_cycles_and_mutables(self):
        scalar={'a':1,'b':2};nested={'value':[]};cycle={};cycle['self']=cycle
        result=clone_state([scalar,scalar,nested,cycle])
        self.assertIs(result[0],result[1]);self.assertIsNot(result[0],scalar)
        self.assertIsNot(result[2]['value'],nested['value'])
        self.assertIs(result[3]['self'],result[3])
