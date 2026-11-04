import copy
import unittest
from unittest.mock import patch

from sc2shop.native.buff_concentration import BONUSES, COMBAT, EXCLUDED
from sc2shop.native.combat_power import final_card_power, final_power, raw_power
from sc2shop.native.scoring import CardStats, scoring_scope
from sc2shop.native.state import Action, Card, Unit
from sc2shop.rl.dashboard_modifications import describe
from sc2shop.rl.native_environment import NativeTrainingEnv
from tests.rule_data import exact
from tests.rule_data import requires_rule_data


@requires_rule_data
class BuffConcentrationTests(unittest.TestCase):
    def setUp(self):
        self.env = NativeTrainingEnv(observation_encoding='structured-v2', power_scoring_v7=True,
                                     power_auras_v8=True)
        self.env.reset(17)
        self.env.state.board = [None] * 8
        self.card = self.install(['Marine'], [])

    def install(self, kinds, upgrades, slot=1):
        card = Card.from_template(self.env.rules.templates[2], slot)
        card.units = [Unit(k) for k in kinds]
        card.upgrades = list(upgrades)
        card.rules = ()
        self.env.state.board[slot] = card
        return card

    def factor(self, card=None):
        with scoring_scope(self.env) as context:
            return context.card(self.card if card is None else card).concentration_multiplier

    def test_all_levels_including_six_and_both_scoring_paths(self):
        for v7 in (False, True):
            self.env.power_scoring_v7 = v7
            for n, bonus in enumerate(BONUSES):
                self.card.upgrades = [17] * n
                with patch.object(CardStats, 'concentration_multiplier', 1.):
                    before = self.env.power()
                self.assertEqual(self.factor(), 1. + bonus)
                self.assertAlmostEqual(self.env.power(), before * (1. + bonus))
                self.assertAlmostEqual(self.env.card_power(self.card), self.env.power())

    def test_excluded_state_and_economy_upgrades_never_fill_slots(self):
        self.assertEqual(EXCLUDED, {1, 15, 25, 26, 38})
        self.card.upgrades = [17, *EXCLUDED]
        self.assertEqual(self.factor(), 1.)
        self.card.upgrades.append(33)
        self.assertEqual(self.factor(), 1.02)
        self.assertEqual(COMBAT | EXCLUDED, set(range(1, 41)))

    def test_disabled_nonstacking_and_stackable_layers(self):
        self.card.upgrades = [17, 31, 31, 31]
        self.assertEqual(self.factor(), 1.02)
        self.env.attribute_upgrades = frozenset((17,))
        self.assertEqual(self.factor(), 1.)
        self.card.upgrades = [17, 17, 17]
        self.assertEqual(self.factor(), 1.04)

    def test_biological_ranged_and_compound_applicability(self):
        cases = [(['SiegeTank'], [17, 22, 23], 1.),
                 (['Hydralisk'], [17, 22, 23], 1.04),
                 (['Zealot'], [17, 36], 1.02),
                 (['Marine'], [17, 36], 1.02),
                 (['Zealot'], [17, 7, 11, 40], 1.08),
                 (['SiegeTank'], [17, 10], 1.02)]
        for kinds, upgrades, expected in cases:
            with self.subTest(kinds=kinds, upgrades=upgrades):
                self.card = self.install(kinds, upgrades)
                self.assertEqual(self.factor(), expected)

    def test_phantoms_helpers_and_empty_cards_do_not_qualify(self):
        self.card.upgrades = [17, 22, 23, 36]
        for units in ([], [Unit('Marine', True)], [Unit('Pylon'), Unit('Reactor')]):
            self.card.units = units
            self.assertEqual(self.factor(), 1.)
        self.card.units = [Unit('SiegeTank'), Unit('Hydralisk', True)]
        self.assertEqual(self.factor(), 1.02)  # tank: damage and range, not biological buffs

    def test_addon_requires_real_matching_hardware(self):
        self.card.upgrades = [17, 14]
        self.assertEqual(self.factor(), 1.)
        self.card.units += [Unit('Reactor', True)]
        self.assertEqual(self.factor(), 1.)
        self.card.units[-1].phantom = False
        self.assertEqual(self.factor(), 1.02)
        self.card.upgrades = [14]
        self.install(['Marine', 'Reactor'], [14], 2)
        self.assertEqual(self.factor(), 1.)  # two aura stacks still occupy one attached upgrade

    def test_shields_need_energy_and_a_nonbuilding_target(self):
        self.card.upgrades = [17, 19]
        self.assertEqual(self.factor(), 1.)
        self.install(['Pylon'], [], 2)
        self.assertEqual(self.factor(), 1.02)
        self.card.units = [Unit('PhotonCannon')]
        self.assertEqual(self.factor(), 1.)

    def test_projection_requires_actual_projection(self):
        self.card.upgrades = [17, 37]
        self.assertEqual(self.factor(), 1.)
        self.card.unit_type3 = 1
        self.assertEqual(self.factor(), 1.02)

    def test_same_kind_has_no_extra_count_from_heroes_or_auras(self):
        self.card.upgrades = [17]
        self.card.units += [Unit('Raynor01'), Unit('HotSLeviathan'), Unit('ArbiterMP')]
        self.card.gold = True
        self.assertEqual(self.factor(), 1.)

    def test_gravity_needs_anti_air_or_the_existing_reflect_synergy(self):
        self.card = self.install(['Zealot'], [17, 34])
        self.assertEqual(self.factor(), 1.)
        self.card.upgrades.append(4)
        self.assertEqual(self.factor(), 1.04)
        self.card = self.install(['Marine'], [17, 34])
        self.assertEqual(self.factor(), 1.02)

    def test_all_forty_definitions_have_explicit_effective_counting(self):
        for upgrade in range(1, 41):
            self.card.upgrades = [17, upgrade]
            expected = 1. if upgrade in EXCLUDED | {14, 19, 28, 37} else 1.02
            with self.subTest(upgrade=upgrade):
                self.assertEqual(self.factor(), expected)

    def test_no_weapon_or_zero_value_helpers_cannot_enable_damage_buff(self):
        self.card = self.install(['Medivac', 'Pylon'], [39, 17])
        self.assertEqual(self.factor(), 1.)
        self.card.upgrades = [39, 10]  # life and the drug's recovery still apply
        self.assertEqual(self.factor(), 1.02)
        self.card.upgrades = [4, 31, 17]  # existing reflect/poison supplies a damage source
        self.assertEqual(self.factor(), 1.04)

    def test_crowding_kerrigan_hero_and_public_scores_are_multiplied_once(self):
        self.card.units = [Unit('Stalker')] * 120 + [Unit('KerriganChar')]
        self.card.upgrades = [17, 33, 10, 36, 39]
        self.env.state.positions['gv_献祭生命值'][1] = 12000.
        for hero in ('雷诺', '锻炉', '攻城坦克'):
            self.env.state.hero = hero
            with patch.object(CardStats, 'concentration_multiplier', 1.):
                old_reward, old_public = self.env.power(), final_power(self.env)
            self.assertAlmostEqual(self.env.power(), old_reward * 1.16)
            self.assertAlmostEqual(final_power(self.env), old_public * 1.16)
            self.assertAlmostEqual(final_card_power(self.env, self.card), final_power(self.env))

    def test_five_buffs_on_core_outscore_three_plus_two(self):
        other = self.install(['Marine'], [], 2)
        self.card.upgrades = [17] * 5
        concentrated = self.env.power()
        self.card.upgrades, other.upgrades = [17] * 3, [17] * 2
        self.assertGreater(concentrated, self.env.power())

    def test_cache_is_read_scoped_and_single_upgrade_skips_unit_masks(self):
        self.card.upgrades = [17, 33]
        with scoring_scope(self.env) as context:
            stats = context.card(self.card)
            self.assertEqual(stats.concentration_multiplier, 1.02)
            with patch('sc2shop.native.buff_concentration.multiplier', side_effect=AssertionError('rescanned')):
                self.assertEqual(stats.concentration_multiplier, 1.02)
        self.card.upgrades = [17]
        with patch('sc2shop.native.buff_concentration.unit_masks', side_effect=AssertionError('unneeded')):
            self.assertEqual(self.factor(), 1.)
        self.card.upgrades = [17, 33, 39]
        self.assertEqual(self.factor(), 1.04)

    def test_reward_only_observation_economy_mask_snapshot_and_rng(self):
        self.card.upgrades = [17, 33, 39]
        self.env.state.choices.clear()
        before = copy.deepcopy(self.env.get_state()), self.env.rng.getstate()
        with patch.object(CardStats, 'concentration_multiplier', 1.):
            old_observation, old_mask = self.env.observe(), self.env.legal_actions()
            old_raw, old_power = raw_power(self.env), self.env.power()
        self.assertTrue(exact(old_observation, self.env.observe()))
        self.assertEqual(old_mask, self.env.legal_actions())
        self.assertEqual(old_raw, raw_power(self.env))
        self.assertAlmostEqual(self.env.power(), old_power * 1.04)
        self.assertTrue(exact(before[0], self.env.get_state()))
        self.assertEqual(before[1], self.env.rng.getstate())

    def test_complete_game_same_actions_inputs_and_rng_only_reward_changes(self):
        self.card.upgrades = [17, 33, 39]
        self.env.state.choices.clear()
        reference = NativeTrainingEnv(observation_encoding='structured-v2', power_scoring_v7=True,
                                      power_auras_v8=True)
        reference.reset(17)
        reference.set_state(self.env.get_state())
        old_reward = new_reward = 0.
        for _ in range(15):
            with patch.object(CardStats, 'concentration_multiplier', 1.):
                old = reference.step(Action('end_turn'))
            new = self.env.step(Action('end_turn'))
            old_reward += old[1]
            new_reward += new[1]
            self.assertTrue(exact(old[0], new[0]))
            self.assertEqual(old[2:4], new[2:4])
            self.assertEqual(reference.legal_actions(), self.env.legal_actions())
            self.assertEqual(reference.rng.getstate(), self.env.rng.getstate())
            self.assertEqual(reference.pool.snapshot(), self.env.pool.snapshot())
            a, b = copy.deepcopy(reference.state), copy.deepcopy(self.env.state)
            a.round_scores = b.round_scores = {}
            self.assertEqual(a, b)
        self.assertNotEqual(old_reward, new_reward)
        self.assertTrue(self.env.state.done)

    def test_protocol_and_dashboard_describe_new_rule_only(self):
        protocol = self.env.protocol
        self.assertEqual(protocol['version'], 'native-reward-rules-v8')
        self.assertEqual(protocol['buff_concentration']['bonuses'], list(BONUSES))
        rows = describe({}, protocol)
        self.assertEqual(len([r for r in rows if r['id'] == 'buff_concentration']), 1)
        historical = dict(protocol)
        historical.pop('buff_concentration')
        self.assertFalse(any(r['id'] == 'buff_concentration' for r in describe({}, historical)))


if __name__ == '__main__':
    unittest.main()
