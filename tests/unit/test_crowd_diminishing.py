import math
import unittest
from types import SimpleNamespace

from sc2shop.native.crowd_diminishing import card_slots, effective, occupancy
from sc2shop.native.rules import load_rules
from sc2shop.native.state import Card, Unit
from tests.rule_data import requires_rule_data


@requires_rule_data
class CrowdDiminishingTests(unittest.TestCase):
    def setUp(self):
        self.rules = load_rules()

    def env(self, *cards, hero='雷诺'):
        state = SimpleNamespace(hero=hero, board=[None, *cards], temporary_units=[],
                                positions={'gv_献祭卡牌额外资源': [0] * (len(cards) + 1)})
        return SimpleNamespace(rules=self.rules, state=state, attribute_upgrades=frozenset(range(1, 41)))

    def card(self, kind, count=1, upgrades=()):
        card = Card.from_template(self.rules.templates[2])
        card.units = [Unit(kind) for _ in range(count)] + [Unit(kind, phantom=True)]
        card.upgrades = list(upgrades)
        return card

    def slots(self, kind, upgrades=(), hero='雷诺'):
        card = self.card(kind, upgrades=upgrades)
        return card_slots(self.env(card, hero=hero), card, kind)

    def test_base_slots_follow_size_and_range(self):
        self.assertEqual([self.slots(k) for k in ('Stalker', 'Roach', 'Hydralisk', 'Ravager', 'Cyclone', 'HunterKiller', 'Ravager2')],
                         [1., 1., 1.25, 1.5, 1.75, .75, 1.])

    def test_range_and_size_upgrades_reduce_slots(self):
        self.assertAlmostEqual(self.slots('Stalker', (11,)), 6 / 7)
        self.assertAlmostEqual(self.slots('Stalker', (11, 11, 40)), 6 / 8.5)
        self.assertAlmostEqual(self.slots('Stalker', (7, 7)), 6 / 8.5)  # does not stack
        self.assertAlmostEqual(self.slots('Hydralisk', (22,)), 1.25 * 5 / 7)  # biological only
        self.assertAlmostEqual(self.slots('Stalker', (22,)), 1.)
        self.assertAlmostEqual(self.slots('Roach', (36,)), .85 ** 2 * 4 / 5)
        self.assertAlmostEqual(self.slots('Roach', (13,)), 1.15 ** 2)
        self.assertEqual(self.slots('Immortal', (5,)), 0.)  # the card flies

    def test_occupancy_skips_phantoms_and_other_units(self):
        cards = self.card('Hydralisk', 4), self.card('Marine', 10), self.card('Stalker', 2, (11,))
        groups = [g for _, g in occupancy(self.env(*cards))]
        self.assertEqual(groups, [{'Hydralisk': (4, 5.)}, {'Stalker': (2, 12 / 7)}])

    def test_effective_slots_decay_smoothly_from_60(self):
        self.assertEqual(effective(60), 60)
        self.assertAlmostEqual(effective(100), 60 + .2 * 40 + .8 * 30 * (1 - math.exp(-40 / 30)))
        marginal = [effective(s + 1) - effective(s) for s in range(0, 400, 10)]
        self.assertTrue(all(a >= b for a, b in zip(marginal, marginal[1:])))  # never rises
        self.assertTrue(all(m > .2 for m in marginal))

    def test_warhounds_do_not_crowd_other_units_but_keep_ground_discount(self):
        from sc2shop.native.shield_melee import ground_only_types
        cards = self.card('WarHound', 100), self.card('WarHoundElite', 100), self.card('Hydralisk', 4)
        self.assertEqual([g for _, g in occupancy(self.env(*cards))], [{'Hydralisk': (4, 5.)}])
        self.assertIn('WarHound', ground_only_types())
        self.assertNotIn('WarHoundElite', ground_only_types())  # Existing air-target capability stays unchanged.

    def test_live_membership_changes_only_on_next_episode_and_restores(self):
        from sc2shop.rl.backends import make_environment
        from sc2shop.native.live_rules import empty_plan, normalize, effective
        env = make_environment(dict(backend='native', live_rules_enabled=True,
                                    power_scoring_v7=True, power_auras_v8=True))
        env.reset(seed=1)
        plan = empty_plan()
        plan['revision'] = 1
        plan['permanent']['reward_parameters'] = {'crowd_enabled_WarHound': 1, 'crowd_enabled_Hydralisk': 0}
        document, _ = effective(normalize(plan, self.rules), 0, self.rules)
        env.stage_live_rules(document)
        self.assertNotIn('WarHound', env.live_crowd_kinds)
        env.reset(seed=2)
        self.assertIn('WarHound', env.live_crowd_kinds)
        self.assertNotIn('Hydralisk', env.live_crowd_kinds)
        self.assertEqual(env.live_crowd_kinds, env.live_public_crowd_kinds)
        restored = make_environment(dict(backend='native', live_rules_enabled=True,
                                         power_scoring_v7=True, power_auras_v8=True))
        restored.restore_replay(env.replay_state())
        self.assertEqual(restored.live_crowd_kinds, env.live_crowd_kinds)

if __name__ == '__main__':
    unittest.main()
