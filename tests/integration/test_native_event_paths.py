"""Exercise rare public economic triggers for every normal and golden card."""
import unittest
from unittest.mock import patch

from . import test_native_economy as fixtures


class NativePublicEventTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.NativeEconomyTests.setUpClass.__func__)
    setUp = fixtures.NativeEconomyTests.setUp
    compare_state = fixtures.NativeEconomyTests.compare_state
    enter_fixture = fixtures.NativeEconomyTests.enter_fixture
    resource_fixture = fixtures.NativeEconomyTests.resource_fixture
    initialize = fixtures.NativeEconomyTests.initialize
    step_pair = fixtures.NativeEconomyTests.step_pair
    drain_modal_fixture = fixtures.NativeEconomyTests.drain_modal_fixture

    def test_upgrade_snapshot_restores_instance_ids_larger_than_board_slots(self):
        self.initialize(17)
        for _ in range(8):
            self.enter_fixture(2,1)
            self.step_pair(20)
        self.enter_fixture(2,1)
        self.assertGreater(self.new.state.board[1].instance_id,7)
        self.resource_fixture('gv_玩家的瓦斯数',100)
        self.step_pair(27)
        saved = self.new.get_state()
        self.assertEqual(saved.state.choices[0].linked,self.new.state.board[1].instance_id)
        self.new.set_state(saved)
        self.compare_state()
        self.step_pair(self.new.actions.index(self.new.legal_actions()[0]))

    def test_ultimate_evolution_includes_elite_roaches_in_order_and_gold_quota(self):
        from sc2shop.native.events import Event, EventKind
        from sc2shop.native.state import Unit
        for gold in (False, True):
            for units in ((('RoachCorpser', False), ('Roach', False), ('RoachCorpser', False)),
                          (('Roach', False), ('RoachCorpser', False), ('Roach', False)),
                          (('RoachCorpser', True), ('RoachCorpser', False), ('Roach', False))):
                with self.subTest(gold=gold, units=units):
                    self.initialize(17)
                    self.enter_fixture(69, 3)
                    self.enter_fixture(40, 2)
                    self.drain_modal_fixture()
                    old_target = self.old._p('gv_cards_of_players')[3]
                    old_target['lv_units'] = len(units)
                    for index, (kind, phantom) in enumerate(units, 1):
                        old_target['lv_unitType'][index] = kind
                        old_target['lv_unitType2'][index] = phantom
                    self.new.state.board[3].units = [Unit(kind, phantom) for kind, phantom in units]
                    self.old._p('gv_cards_of_players')[2]['lv_evolved'] = gold
                    self.new.state.board[2].gold = gold
                    self.compare_state()
                    self.old.runtime.call('gf_卡牌自身进场特效检验', 1, 2, True)
                    self.new.events.emit(Event(EventKind.SELF_ENTER, 2), slots=(2,))
                    self.compare_state()
                    converted = 2 if gold else 1
                    self.assertEqual([u.type for u in self.new.state.board[3].units],
                                     ['Brutalisk2'] * converted + [kind for kind, _ in units[converted:]])
                    self.assertEqual([u.phantom for u in self.new.state.board[3].units],
                                     [phantom for _, phantom in units])

    def test_checkpoint_ultimate_evolution_targeted_deployment_regression(self):
        cases = ((19152, 3, (0, 2, 0, 12, 0, 2, 41, 0, 2, 0, 2, 0, 5, 7, 35)),
                 (19133, 5, (0, 2, 0, 7, 0, 2, 0, 2, 0, 7, 8, 0, 6, 8, 5, 0, 5, 35, 2,
                              0, 0, 2, 0, 17, 47, 13, 47, 0, 26, 96, 8, 26, 4, 47, 14,
                              47, 17, 47, 25, 5, 35, 23, 0, 9, 16, 47, 0, 12, 15, 16,
                              24, 41, 39)))
        for seed, slot, actions in cases:
            with self.subTest(seed=seed):
                self.initialize(seed)
                for action in actions:
                    self.step_pair(action)
                self.assertEqual(self.new.state.board[slot].units[1].type, 'Brutalisk2')

    def test_fused_removal_continues_or_stops_remaining_roles_like_oracle(self):
        for first, second, action in ((131, 4, 2), (4, 131, 2), (163, 23, 0), (23, 163, 0), (134, 23, 0)):
            with self.subTest(first=first, second=second, action=action):
                self.initialize(17)
                self.enter_fixture(first, 1)
                self.drain_modal_fixture()
                self.enter_fixture(second, 5)
                self.drain_modal_fixture()
                self.enter_fixture(89, 3)
                self.step_pair(34)
                self.step_pair(38)
                self.drain_modal_fixture()
                self.resource_fixture('gv_玩家的晶体矿数', 100)
                native_call = self.old.runtime.host.call
                def cosmetic_native(name, *args):
                    if name == 'RegionGetCenter': return (0., 0.)
                    if name == 'UnitCreateEffectPoint': return None
                    return native_call(name, *args)
                with patch.object(self.old.runtime.host, 'call', cosmetic_native):
                    self.step_pair(action)
                    self.drain_modal_fixture()

    def test_normal_cards_refresh_tavern_card_upgrade_and_rapid_production(self):
        self._exercise_public_events((False,))

    def test_golden_cards_refresh_tavern_card_upgrade_and_rapid_production(self):
        self._exercise_public_events((True,))

    def _exercise_public_events(self, gold_modes):
        from sc2shop.native.events import HANDLERS, Event, EventKind, grant_units
        from sc2shop.native.production import change_addon
        from sc2shop.native.state import CardRules
        for gold in gold_modes:
            for template in getattr(self, 'diagnostic_templates', HANDLERS):
                if self.new.rules.templates[template].identity == 3:
                    continue
                with self.subTest(template=template, gold=gold):
                    self.initialize(0 if template == 108 else 17)
                    for partner, slot in ((2, 1), (23, 2), (48, 5), (7, 6)):
                        self.enter_fixture(partner, slot)
                        self.drain_modal_fixture()
                    self.enter_fixture(template, 4)
                    self.drain_modal_fixture()
                    card = self.new.state.board[4]
                    if gold and card:
                        expected = self.old._p('gv_cards_of_players')[4]
                        card.gold = expected['lv_evolved'] = True
                        card.effect_text = expected['lv_specialString'] = self.new.rules.templates[template].data['lv_specialString']
                        card.rules, card.behavior = (CardRules(template),), 'template'
                        self.old.runtime.call('gf_卡牌自身进场特效检验', 1, 4, True)
                        self.new.events.emit(Event(EventKind.SELF_ENTER, 4), slots=(4,))
                        self.drain_modal_fixture()
                    self.resource_fixture('gv_玩家的晶体矿数', 100)
                    self.resource_fixture('gv_玩家的瓦斯数', 12)
                    self.step_pair(2)
                    self.drain_modal_fixture()
                    for _ in range(5):
                        self.step_pair(1)
                        self.drain_modal_fixture()
                    # Mechanical-only and biological reserves exercise both
                    # empty and nonempty copy-center candidate lists.
                    for slot, reserve in ((9, 50), (10, 23)):
                        self.old.runtime.call('gf_设置商品模板', 1, slot, reserve, 0)
                        self.new._set_good(slot, reserve)
                    self.compare_state()
                    if self.new.state.board[4] and self.new.action_mask()[30]:
                        self.step_pair(30)
                        self.drain_modal_fixture()
                    card = self.new.state.board[4]
                    if card:
                        if not any(u.type in ('Reactor', 'TechLab', 'TechReactor') for u in card.units):
                            self.old.runtime.call('gf_为玩家上场卡牌添加单位', 1, 4, 'Reactor', 1, 0, False)
                            grant_units(self.new, 4, 'Reactor', 1)
                        self.old.runtime.call('gf_为玩家卡牌更改挂件', 1, 4, 'TechReactor', True)
                        change_addon(self.new, 4, 'TechReactor', True)
                        self.compare_state()
                        self.drain_modal_fixture()
                    native_call = self.old.runtime.host.call
                    def cosmetic_native(name, *args):
                        if name == 'RegionGetCenter':
                            return (0., 0.)
                        if name == 'UnitCreateEffectPoint':
                            return None
                        return native_call(name, *args)
                    with patch.object(self.old.runtime.host, 'call', cosmetic_native):
                        self.step_pair(0)
                        self.drain_modal_fixture()
