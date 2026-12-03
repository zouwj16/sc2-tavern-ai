import unittest
from types import SimpleNamespace

from sc2shop.native.rules import load_rules
from sc2shop.rl.native_environment import NativeTrainingEnv


class RewardProtocolTests(unittest.TestCase):
    def test_attachment_and_shrink_beam_are_marked(self):
        env = SimpleNamespace(
            rules=load_rules(),
            turn_action_limit=100, auxiliary_target_mask=True,
            action_hygiene=False, early_score_weight=0., round_score_weights=None,
            protoss_t6_entry_bonus=0., tavern_reward_protocol=False,
            freeze_purchase_commitment=False, power_scoring_v7=True,
            power_auras_v8=True, observation_encoding='structured-v2',
            freeze_end_turn=True,
        )
        protocol = NativeTrainingEnv.protocol.fget(env)
        self.assertEqual(protocol['version'], 'native-reward-rules-v8')
        self.assertEqual(protocol['buff_concentration']['bonuses'], [0.,0.,.02,.04,.08,.16,.32])
        self.assertEqual(protocol['addon_synergy_upgrade_id'], 14)
        self.assertEqual(protocol['addon_synergy_coefficient'], .075)
        self.assertEqual(protocol['addon_synergy_max_stacks'], 2)
        self.assertEqual(protocol['shrink_beam_upgrade_id'], 36)
        self.assertEqual(protocol['shrink_beam_ranged_coefficient'], .15)
        self.assertEqual(protocol['shrink_beam_melee_coefficient'], .05)


if __name__ == '__main__':
    unittest.main()
