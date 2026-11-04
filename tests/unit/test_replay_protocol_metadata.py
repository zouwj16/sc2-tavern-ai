"""Descriptive protocol edits do not invalidate otherwise compatible snapshots."""
import copy
import unittest

from sc2shop.native.state import Action
from sc2shop.rl.live_environment import LiveTrainingEnv
from sc2shop.rl.native_environment import NativeTrainingEnv


class ReplayProtocolMetadataTests(unittest.TestCase):
    def test_old_or_missing_descriptions_restore_the_same_state(self):
        for kind in (NativeTrainingEnv, LiveTrainingEnv):
            with self.subTest(environment=kind.__name__):
                env = kind(power_scoring_v7=True)
                env.reset(17); env.step(Action('freeze'))
                replay, saved = env.replay_state(), env.get_state()
                replay['protocol'] = dict(version='older-reward-description', shrink_beam_melee_coefficient=0.)
                env.reset(18)
                env.restore_replay(replay)
                self.assertEqual(env.get_state(), saved)
                replay.pop('protocol')
                env.reset(19); env.restore_replay(replay)
                self.assertEqual(env.get_state(), saved)

    def test_incompatible_structure_and_history_still_fail(self):
        for kind in (NativeTrainingEnv, LiveTrainingEnv):
            env = kind(); env.reset(17)
            replay = env.replay_state()
            for key, value in [('schema', 'wrong-layout'), ('rules_fingerprint', 'wrong-rules'),
                               ('backend', 'other'), ('replay_format_version', 99),
                               ('seed', 18), ('actions', [1])]:
                with self.subTest(environment=kind.__name__, field=key):
                    changed = copy.deepcopy(replay); changed[key] = value
                    with self.assertRaises(ValueError): env.restore_replay(changed)


if __name__ == '__main__': unittest.main()
