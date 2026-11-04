"""Sequential hero decisions, state visibility, and deterministic continuation."""
import unittest
import numpy as np
import torch

from sc2shop.native.heroes import NAMES, IDS
from sc2shop.native.state import Action, Unit, InvalidAction
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.models.policy import Policy, collate


class HeroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def env(self, name):
        env = NativeTrainingEnv(hero=name, observation_encoding='structured-v2')
        env.reset(17)
        return env

    def act(self, env, kind, index=0):
        return env.step(Action(kind, index))

    def drain(self, env):
        for _ in range(100):
            if not env._pending():
                return
            env.step(env.legal_actions()[0])
        self.fail('Pending selector did not terminate')

    def test_compact_actions_and_all_heroes_model_rollouts_restore(self):
        for name in NAMES:
            with self.subTest(hero=name):
                env = self.env(name)
                self.assertEqual(len(env.actions), 88)
                self.assertFalse(any(a.kind == 'swap' for a in env.actions))
                self.assertEqual([a for a in env.actions if a.kind == 'hero_skill'], [Action('hero_skill')])
                obs = env.observe()
                self.assertEqual(obs['heroes'][0], IDS[name])
                model = Policy(env.schema, obs['cards'].shape[1], len(obs['global']), 32, 1)
                rng = np.random.default_rng(18)
                for _ in range(60):
                    with torch.no_grad():
                        dist, value = model(collate([obs], 'cpu'))
                    self.assertTrue(torch.isfinite(value).all())
                    mask = np.flatnonzero(obs['mask'])
                    action = int(rng.choice(mask))
                    saved = env.get_state()
                    first = env.step(action)
                    env.set_state(saved)
                    second = env.step(action)
                    self.assertEqual(first[1:4], second[1:4])
                    for key in ('cards', 'heroes', 'hero_features', 'mask', 'global'):
                        np.testing.assert_array_equal(first[0][key], second[0][key])
                    obs = second[0]
                    if env.state.done:
                        break

    def test_drone_and_adjutant_round_economy(self):
        e = self.env('工蜂')
        gas = e.state.player['gv_玩家的瓦斯数']
        self.assertGreaterEqual(gas, 1)
        self.act(e, 'end_turn')
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], e.state.player['gv_玩家的晶体矿上限'] + 1)
        e = self.env('副官')
        self.act(e, 'end_turn')
        self.assertEqual(e.state.player['gv_玩家免费刷新次数'], 2)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], e.state.player['gv_玩家的晶体矿上限'] + 1)

    def test_mira_entry_and_threshold_decay(self):
        e = self.env('米拉')
        before = e.state.player['gv_玩家的晶体矿数']
        e._enter_card(2, 1)
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], before + 1)
        tier = e.state.hero_state['mira_tier']
        self.act(e, 'end_turn')
        self.assertEqual(e.state.hero_state['mira_tier'], max(1, tier - 1))

    def test_diamondback_and_mutalisk_discover(self):
        e = self.env('响尾蛇')
        e.change_minerals(20)
        for _ in range(3): self.act(e, 'refresh')
        self.assertEqual(len(e.state.choices[0].rows), 3)
        self.assertEqual(e.state.hero_state['used'], 1)
        e = self.env('异龙')
        self.act(e, 'hero_skill')
        self.assertEqual(len(e.state.choices[0].rows), 4)
        self.assertTrue(all(e.rules.templates[o.value].race == 1 for o in e.state.choices[0].rows))
        self.drain(e)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_nova_auxiliary_offer_and_full_reserve(self):
        e = self.env('诺娃')
        self.assertEqual(len(e.state.choices[0].rows), 2)
        self.assertTrue(all(154 <= o.value <= 160 for o in e.state.choices[0].rows))
        self.drain(e)
        for slot in range(9, 15): e._set_good(slot, 2)
        self.act(e, 'end_turn')
        self.assertFalse(e.state.choices)

    def test_reaper_deployment_and_discount(self):
        e = self.env('收割者')
        e._set_good(1, 2)
        self.act(e, 'buy', 1)
        self.assertIsNotNone(e.state.selection)
        self.act(e, 'position', 4)
        self.assertEqual(e.state.board[4].template_id, 2)
        self.assertEqual(e._hero_discount(2), 0)
        self.assertEqual(e._hero_discount(5), 1)

    def test_raynor_effect_choices_are_visible_and_restore(self):
        for option in (1, 2):
            e = self.env('雷诺')
            e._enter_card(2, 1)
            before = len(e.state.board[1].units)
            self.act(e, 'hero_skill')
            self.act(e, 'position', 1)
            obs = e.observe()
            self.assertFalse(np.array_equal(obs['sequences'][21], obs['sequences'][22]))
            golden_token = e.encoder.ids['upgrade:6']
            self.assertIn(golden_token, obs['sequences'][21][:, 0])
            self.assertNotIn(e.encoder.ids['upgrade:10'], obs['sequences'][21][:, 0])
            e.set_state(e.get_state())
            self.act(e, 'choose', option)
            self.assertTrue(e.state.board[1].gold)
            if option == 1:
                self.assertIn(6, e.state.board[1].upgrades)
                self.assertNotIn(10, e.state.board[1].upgrades)
                self.assertEqual(e.rules.upgrades['6']['lv_升级名称'], '金光闪闪')
            else: self.assertGreater(len(e.state.board[1].units), before)
            self.assertNotIn(Action('hero_skill'), e.legal_actions())

    def test_hercules_two_targets_and_delayed_rewards(self):
        e = self.env('大力神')
        self.drain(e)
        self.assertTrue(e.state.hero_state['reserved3'])
        self.assertTrue(e.state.hero_state['reserved5'])
        e._enter_card(2, 1)
        instance = e.state.board[1].instance_id
        self.act(e, 'hero_skill')
        self.act(e, 'position', 1)
        self.assertEqual(e.state.hero_state['source'], 1)
        e.set_state(e.get_state())
        self.act(e, 'position', 7)
        self.assertEqual(e.state.board[7].instance_id, instance)
        self.assertIsNone(e.state.board[1])
        self.assertEqual(e.turn_steps, 1)
        e.change_minerals(100)
        self.act(e, 'upgrade_tavern')
        self.act(e, 'upgrade_tavern')
        self.assertIn(e.state.hero_state['reserved3'], e.state.shop[9:15])

    def test_orbital_auxiliary_scores_ten_percent_and_reward(self):
        from sc2shop.native.environment import ATTRIBUTE_UPGRADES
        from sc2shop.rl.environment import ATTRIBUTE_UPGRADES as SOURCE_ATTRIBUTES
        self.assertEqual(ATTRIBUTE_UPGRADES, frozenset(SOURCE_ATTRIBUTES))
        e = self.env('诺娃')
        self.drain(e)
        e._enter_card(2, 1)
        card = e.state.board[1]
        card.units = [Unit('Marine') for _ in range(10)]
        card.rules, card.upgrades = (), []
        e._set_good(9, 156)
        before = e.power()
        reward = self.act(e, 'play', 1)[1]
        reward += self.act(e, 'position', 1)[1]
        self.assertIn(2, card.upgrades)
        self.assertAlmostEqual(before, 500.)
        self.assertAlmostEqual(e.power(), 550.)
        self.assertAlmostEqual(reward, 50. / e.scale)
        e.state.round = 7
        self.act(e, 'end_turn')
        self.assertAlmostEqual(e.state.round_scores[7], 550.)

    def test_other_excluded_upgrades_score_outcomes_without_flat_bonus(self):
        from sc2shop.native import upgrades
        for upgrade in (15, 25, 26, 38):
            with self.subTest(upgrade=upgrade):
                e = self.env('工蜂')
                e._enter_card(2, 1)
                card = e.state.board[1]
                card.units = [Unit('Marine') for _ in range(10)]
                card.rules, card.upgrades = (), []
                self.assertNotIn(upgrade, e.attribute_upgrades)
                self.assertTrue(upgrades.add(e, 1, upgrade))
                # Warp adds a High Templar (200); the existing ground-only
                # penalty discounts its share of the 700-resource army.
                self.assertAlmostEqual(e.power(), 500.+200.*(1-.3*200./700.) if upgrade == 15 else 500.)
                if upgrade == 25:
                    self.assertEqual(card.behavior, 'miner')
                elif upgrade == 26:
                    self.assertEqual(sum(u.type == 'RavenRepairDrone' for u in card.units), 4)
                elif upgrade == 38:
                    self.assertEqual(sum(u.type == 'MatriarchDNAPickup' for u in card.units), 5)
                    removed = type(card).from_template(e.rules.templates[2])
                    removed.race = 3
                    upgrades.sale_any(e, removed)
                    self.assertAlmostEqual(e.power(), 500. + e.rules.unit_value('PrimalMutalisk'))

    def test_artanis_tenth_entry_and_forge_cap(self):
        e = self.env('阿塔尼斯')
        e.state.hero_state['entry_count'] = 9
        e._enter_card(2, 1)
        card = e.state.board[1]
        self.assertTrue(card.artanis_guard)
        self.assertEqual((card.tier, card.race, card.identity), (6, 2, 8))
        self.assertIn('ArtanisVoid', [u.type for u in card.units])
        before = sum(u.type == 'ZealotAiur2' for u in card.units)
        self.act(e, 'end_turn')
        self.assertEqual(sum(u.type == 'ZealotAiur2' for u in card.units), before + 2)
        e = self.env('锻炉')
        e.state.hero_state['forge_points'] = 998
        e._enter_card(2, 1)
        self.act(e, 'sell', 1)
        self.assertEqual(e.state.hero_state['forge_points'], 999)

    def test_stalker_mule_and_probe(self):
        e = self.env('追猎者')
        e.change_minerals(100)
        original_goods = tuple(e.state.shop_ids[1:4])
        self.act(e, 'reserve', 1)
        self.assertTrue(all(a != b for a, b in zip(original_goods, e.state.shop_ids[1:4])))
        self.assertEqual(e.state.hero_state['progress'], 1)
        for _ in range(2): self.act(e, 'refresh')
        self.assertEqual(e.state.hero_state['upgraded'], 1)
        e = self.env('矿骡')
        before = e.state.player['gv_玩家的晶体矿数']
        self.act(e, 'hero_skill')
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], before + e.state.player['gv_玩家的晶体矿上限'])
        self.act(e, 'end_turn')
        self.assertEqual(e.state.player['gv_玩家的晶体矿数'], 2)
        self.assertNotIn(Action('hero_skill'), e.legal_actions())
        self.act(e, 'end_turn')
        self.assertIn(Action('hero_skill'), e.legal_actions())
        e = self.env('探机')
        e._enter_card(2, 1)
        self.assertIn('Pylon', [u.type for u in e.state.board[1].units])
        self.act(e, 'hero_skill'); self.act(e, 'position', 1)
        self.assertEqual(sum(u.type == 'VoidPylon' for u in e.state.board[1].units), 2)

    def test_exact_combat_modifiers_and_explicit_proxy(self):
        from sc2shop.native.hero_combat import modifiers, bonus
        e = self.env('蟑螂')
        self.assertEqual(modifiers(e, 'Immortal')['shields'], 1.4)
        e = self.env('锻炉')
        e.state.hero_state['forge_points'] = 100
        self.assertEqual(modifiers(e, 'Marine')['damage'], 1.5)
        self.assertEqual(modifiers(e, 'VikingFighter')['damage'], 1.)
        self.assertEqual(modifiers(e, 'Immortal')['shields'], 1.)
        e = self.env('护盾电池')
        for time, expected in ((19.99, False), (20, True), (27.99, True), (28, False)):
            self.assertEqual(modifiers(e, 'Marine', time)['invulnerable'], expected)
        e._enter_card(2, 1)
        from sc2shop.native.scoring import context_for
        from sc2shop.native.power_buffs import attribute_multiplier
        card = e.state.board[1]
        context = context_for(e)
        expected = .2 * sum(context.unit_values[u.type] for u in context.card(card).real_units) * attribute_multiplier(e, card)
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(bonus(e, card), expected)
        e.hero_combat_horizon = 19
        self.assertAlmostEqual(bonus(e, card), expected)

    def test_forge_bonus_keeps_ground_units_after_lift(self):
        from sc2shop.native.hero_combat import bonus
        e = self.env('锻炉')
        e.state.hero_state['forge_points'] = 100
        e._enter_card(2, 1)
        card = e.state.board[1]
        card.upgrades = [5]  # 力大砖飞

        card.units = [Unit('Marine')]
        marine = bonus(e, card)
        self.assertGreater(marine, 0.)
        card.units = [Unit('VikingFighter')]
        self.assertAlmostEqual(bonus(e, card), 0.)
        card.units = [Unit('Colossus')]
        colossus = bonus(e, card)
        self.assertGreater(colossus, 0.)
        card.units = [Unit('Marine'), Unit('Colossus')]
        self.assertGreater(bonus(e, card), max(colossus, marine))

        card.upgrades = []
        card.units = [Unit('Marine')]
        self.assertGreater(bonus(e, card), 0.)

    def test_same_card_shared_identity_distinct_zones(self):
        from sc2shop.native.state import ChoiceOption
        e = self.env('工蜂')
        e._set_good(1, 2); e._set_good(9, 2)
        c = e._new_choice(''); c.purpose = 'hero_discover'
        c.options = (ChoiceOption(1, 2, affected=1),)
        obs = e.observe()
        self.assertEqual(list(obs['ids'][[0, 8, 21], 0]), [2, 2, 2])
        self.assertEqual(list(np.expm1(obs['cards'][[0, 8, 21], 0]).round()), [0, 1, 3])
        np.testing.assert_array_equal(obs['sequences'][0], obs['sequences'][8])
        # Discovery carries additional option semantics, preserving base identity.
        self.assertGreater(len(obs['sequences'][21]), len(obs['sequences'][0]))


if __name__ == '__main__':
    unittest.main()
