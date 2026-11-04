"""Full snapshot isolation and native synchronous transport regressions."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sc2shop.native.snapshot_copy import clone_state
from sc2shop.native.state import CardChoice,ChoiceOption,PendingReward
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.sampling.vector import Slot,VectorEnv,WorkerFailure


class EnvironmentSamplingOptimizationTests(unittest.TestCase):
    def assert_observation(self,a,b):
        self.assertEqual(set(a),set(b))
        for key in a:
            if key=='sequences':
                self.assertEqual(len(a[key]),len(b[key]))
                for x,y in zip(a[key],b[key]):np.testing.assert_array_equal(x,y)
            else:np.testing.assert_array_equal(a[key],b[key])

    def test_explicit_slot_seeds_reuse_environment_and_preserve_default_seed_stream(self):
        from sc2shop.rl.backends import make_environment
        config={'backend':'native'}
        with patch('sc2shop.rl.sampling.vector.make_environment',wraps=make_environment) as factory:
            slot=Slot(config,17,3);environment=slot.env;encoder=environment.encoder
            for seed in (200000000,200000003):
                observation=slot.reset(seed)
                fresh=make_environment(config);expected,_=fresh.reset(seed)
                self.assert_observation(observation,expected)
                for _ in range(100):
                    action=int(np.flatnonzero(slot.last_mask)[0])
                    actual=slot.step(action);reference=fresh.step(action)
                    self.assert_observation(actual[0],reference[0])
                    self.assertEqual(actual[1:],reference[1:])
                    if actual[2]:break
                self.assertTrue(slot.env.state.done)
                self.assertIs(slot.env,environment);self.assertIs(slot.env.encoder,encoder)
            self.assertEqual(factory.call_count,1)
            self.assertEqual(slot.next_seed,17)
            slot.reset();self.assertEqual(slot.env.seed,17);self.assertEqual(slot.next_seed,20)

    def test_complete_state_copy_matches_deepcopy_and_preserves_aliases(self):
        env=NativeTrainingEnv();env.reset(17);env.step(6)
        state=env.state
        state.retired_cards[42]=state.board[1]
        state.round_start_rewards.append(PendingReward('minerals',2,1))
        state.choices.append(CardChoice(1,1,(),options=(ChoiceOption(3,2),)))
        unit=state.board[1].units[0]
        unit.extension={'values':[3,4]};state.testing_units=[unit,unit]
        actual=clone_state(state);expected=copy.deepcopy(state)
        self.assertEqual(actual,expected)
        self.assertIs(actual.retired_cards[42],actual.board[1])
        self.assertIs(actual.testing_units[0],actual.testing_units[1])
        self.assertIs(actual.testing_units[0],actual.board[1].units[0])
        actual.board[1].units[0].extension['values'].append(5)
        actual.player['gv_玩家的晶体矿数']=999
        actual.positions['gv_献祭卡牌额外资源'][1]=999
        actual.reward_indices.pop();actual.trace.append(3);actual.choices[0].selected=2
        self.assertEqual(unit.extension,{'values':[3,4]})
        self.assertEqual(len(state.reward_indices),2000)
        self.assertNotEqual(actual.player,state.player)
        self.assertEqual(state.choices[0].selected,0)

    def test_copy_cycles_recursive_tuple_and_extension_protocol(self):
        values=[];pair=(values,);values.append(pair)
        actual=clone_state({'one':values,'two':values})
        self.assertIs(actual['one'],actual['two'])
        self.assertIs(actual['one'][0][0],actual['one'])
        self.assertIsNot(actual['one'],values)
        class Extension:
            def __deepcopy__(self,memo):return ['extension']
        self.assertEqual(clone_state([Extension()]),[['extension']])

    def test_observation_template_cache_never_exposes_mutable_storage(self):
        env=NativeTrainingEnv();before,_=env.reset(17);state=env.get_state()
        observation=env.observe()
        for value in observation['sequences']:value[:]=-999
        for key in ['cards','global','ids','mask','present','context']:observation[key][:]=0
        self.assert_observation(env.observe(),before)
        self.assertEqual(env.get_state(),state)
        env.attribute_upgrades=frozenset()
        from sc2shop.native.structured_observation_v2 import EntityObservationEncoder
        self.assert_observation(env.observe(),EntityObservationEncoder(env.rules).observe(env))

    def test_failed_observation_or_interruption_rolls_back_everything(self):
        env=NativeTrainingEnv();env.reset(17);env.step(6)
        before=env.get_state();observation=env.observe()
        for error in [RuntimeError('observe failed'),KeyboardInterrupt()]:
            with patch.object(env,'observe',side_effect=error):
                with self.assertRaises(type(error)):env.step(0)
            self.assertEqual(env.get_state(),before)
            self.assert_observation(env.observe(),observation)
        env.step(0);env.set_state(before)
        self.assertEqual(env.get_state(),before)

    def test_batched_sync_matches_serial_and_restores_across_autoresets(self):
        config={'backend':'native'}
        with VectorEnv(5,config,17,parallel=False) as serial,VectorEnv(5,config,17,workers=2) as parallel:
            a=serial.call('reset');b=parallel.call('reset')
            for x,y in zip(a,b):self.assert_observation(x[0],y[0])
            for turn in range(34):
                a=serial.call('step',[0]*5);b=parallel.call('step',[0]*5)
                for x,y in zip(a,b):
                    self.assert_observation(x[0],y[0]);self.assertEqual(x[1:],y[1:])
                if turn==6:
                    saved=parallel.call('save');parallel.call('load',saved)
            self.assertEqual(serial.call('save'),parallel.call('save'))
            self.assertFalse(parallel.pending)
            with self.assertRaisesRegex(NotImplementedError,'unsupported'):
                parallel.send_steps([0,2],[0,0])

    def test_batch_failure_identifies_slot_and_keeps_error_latched(self):
        with tempfile.TemporaryDirectory() as folder:
            with VectorEnv(4,{'backend':'native'},17,workers=2,failure_dir=folder) as vector:
                vector.call('reset')
                with self.assertRaises(WorkerFailure) as caught:vector.call('step',[0,0,53,0])
                failure=caught.exception.payload
                self.assertEqual(failure['environment'],2)
                self.assertEqual(failure['failed_command'],('step',53))
                self.assertFalse(failure['retryable'])
                self.assertEqual(failure['replay']['actions'],[])
                evidence=json.loads((Path(folder)/'env_2.json').read_text(encoding='utf8'))
                self.assertEqual(evidence['environment'],2)
                with self.assertRaises(WorkerFailure):vector.call('step',[0]*4)

    def test_single_slot_failure_uses_same_diagnostics_and_stays_latched(self):
        with tempfile.TemporaryDirectory() as folder:
            with VectorEnv(2,{'backend':'native'},17,workers=1,failure_dir=folder) as vector:
                vector.call('reset')
                with self.assertRaises(WorkerFailure) as caught:vector.call('step',[0,53])
                failure=caught.exception.payload
                self.assertEqual(failure['environment'],1)
                self.assertEqual(failure['error_type'],'InvalidAction')
                self.assertFalse(failure['retryable'])
                self.assertEqual(failure['failed_command'],('step',53))
                evidence=json.loads((Path(folder)/'env_1.json').read_text(encoding='utf8'))
                self.assertEqual(evidence['replay'],failure['replay'])
                with self.assertRaises(WorkerFailure) as repeated:vector.call('step',[0,0])
                self.assertEqual(repeated.exception.payload,failure)


if __name__=='__main__':unittest.main()
