"""Migration differential tests against the experimental legacy simulator."""
import dataclasses
import random
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from sc2shop.native.environment import NativeEconomy
from sc2shop.native.state import Action, InvalidAction, UnsupportedRule
from sc2shop.rl.environment import TrainingEnv, PLAYER_GLOBALS

from .test_native_pool import oracle_pool


def assert_observation(test, actual, expected):
    test.assertEqual(set(actual), set(expected))
    for name, value in actual.items():
        if name == 'sequences':
            test.assertEqual(len(value), len(expected[name]))
            for i, sequence in enumerate(value):
                np.testing.assert_array_equal(sequence, expected[name][i], err_msg='sequence {}'.format(i))
        else:
            other = expected[name]
            if name == 'mask' and len(value) == 88 and len(other) == 217:
                # Explicit projection of the historical oracle's action contract.
                other = other[list(range(53)) + list(range(95, 128)) + [142, 216]]
            np.testing.assert_array_equal(value, other, err_msg=name)


class NativeEconomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = TrainingEnv()

    def setUp(self):
        self.new = NativeEconomy()

    def compare_state(self, compare_scores=True):
        old, new = self.old, self.new
        state, runtime = new.state, old.runtime
        self.assertEqual(state.round, runtime.get('gv_回合数'))
        self.assertEqual(state.phase, 'shop_end' if state.done else 'shop')
        self.assertEqual(state.steps, old.steps)
        self.assertEqual(state.done, old.truncated)
        self.assertEqual([self.old.actions.index(type(self.old.actions[0])(**dataclasses.asdict(new.actions[i]))) for i in state.trace], old.trace)
        if compare_scores:
            self.assertEqual(state.round_scores, old.round_scores)
        self.assertEqual(list(state.packs), old.episode_packs)
        for key in PLAYER_GLOBALS + tuple(old.counter_names):
            self.assertEqual(state.player[key], old._p(key), key)
        for key, count in old.position_arrays:
            self.assertEqual(state.positions[key], [old._p(key)[i] for i in range(count)], key)
        for key, values in (('gv_card_templates_of_players_in_shop', state.shop),
                            ('gv_陈列的商品的卡牌的ID记录', state.shop_ids)):
            self.assertEqual(values, [old._p(key)[i] for i in range(15)], key)
        self.assertEqual(state.next_shop_id, runtime.get('gv_陈列的商品的卡牌的ID'))
        self.assertEqual(state.next_board_id, runtime.get('gv_卡牌id'))
        choice_ids = old._p('gv_选择对话框有效索引列表')
        count = old._p('gv_选择对话框有效索引列表长度')
        self.assertEqual([choice.id for choice in state.choices], [choice_ids[i] for i in range(1, count + 1)])
        for choice in state.choices:
            expected = old._p('gv_所有选择对话框')[choice.id]
            rows = old._field(expected, 'lv_所有选项')
            self.assertEqual(tuple(option.value for option in choice.rows),
                             tuple(old._field(rows[i], 'lv_值') for i in range(1, old._field(expected, 'lv_选项数量') + 1)))
            for index, option in enumerate(choice.rows, 1):
                for name, value in (('lv_类型',option.kind), ('lv_受影响值',option.affected),
                                    ('lv_布尔',option.boolean), ('lv_接受鼠标',option.accepts_mouse),
                                    ('lv_值字符串',option.value_string)):
                    self.assertEqual(value, old._field(rows[index], name), name)
        for slot in range(1, 8):
            actual, expected = state.board[slot], old._p('gv_cards_of_players')[slot]
            if actual is None:
                self.assertEqual(expected['lv_index'], 0)
                continue
            self.assertEqual(actual.scalars(), [expected[key] for key in old.schema['card_scalars']])
            self.assertEqual(actual.name, expected['lv_name'])
            self.assertEqual(actual.effect_text, expected['lv_specialString'])
            self.assertEqual(actual.custom, [expected['lv_customValue1'][i] for i in range(21)])
            self.assertEqual([(unit.type, unit.phantom) for unit in actual.units],
                             [(expected['lv_unitType'][i], expected['lv_unitType2'][i])
                              for i in range(1, expected['lv_units'] + 1)])
            self.assertEqual(actual.upgrades, [expected['lv_effect'][i] for i in range(1, expected['lv_effects'] + 1)])
        self.assertEqual(tuple(tuple(b) for b in new.pool.buckets), oracle_pool(runtime))
        self.assertEqual(new.pool.remaining,
                         [runtime.get('gv_卡牌模板卡池剩余数量')[i] for i in range(len(new.pool.remaining))])
        self.assertEqual(new.rng.getstate(), runtime.host.rng.getstate())
        self.assertEqual(state.upgrade_counts, [old._p('gv_升级选取统计')[i] for i in range(101)])
        from sc2shop.native.rewards import display
        for timing, queue in (('开始',state.round_start_rewards), ('结束',state.round_end_rewards)):
            indices = old._p('gv_玩家的回合' + timing + '奖励字符串通用池子索引')
            self.assertEqual([reward.index for reward in queue], [indices[i] for i in range(1,len(queue)+1)])
            self.assertEqual([display(reward,timing) for reward in queue],
                             [runtime.get('gv_字符串通用池子')[indices[i]] for i in range(1,len(queue)+1)])
        capacity = runtime.get('gv_字符串通用池子剩余容量')
        self.assertEqual(state.reward_indices,
                         [runtime.get('gv_字符串通用池子索引栈')[i] for i in range(1,capacity+1)])
        for index,(template,remaining,serial) in state.greedy_data.items():
            self.assertEqual('[{}]({}){{{}}}'.format(template,remaining,serial), runtime.get('gv_字符串通用池子')[index])
        self.assertEqual(state.greedy_serial, runtime.get('gv_贪得无厌计数器'))
        self.assertEqual(state.conditional_discover_count, runtime.get('gv_寻找四张特定条件的不重复的数量'))
        self.assertEqual(state.conditional_discover_templates,
                         [runtime.get('gv_寻找四张特定条件的不重复卡牌模板')[i] for i in range(5)])
        self.assertEqual(state.narud_destroyed,
                         {i for i in range(1,179) if old._p('gv_纳鲁德摧毁记录')[i]})
        self.assertEqual(state.testing_units,
                         [old._p('gv_临时单位记录')[i] for i in range(1,old._p('gv_临时单位数量')+1)])
        self.assertEqual(state.mobilized_units,
                         [old._p('gv_战争动员单位记录')[i] for i in range(1,old._p('gv_战争动员单位数量记录')+1)])
        temporary = []
        for index in range(old._p('gv_玩家利用的临时卡牌数量')+1):
            expected = old._p('gv_tempCard')[index]
            temporary += [(expected['lv_unitType'][i],expected['lv_unitType2'][i]) for i in range(1,expected['lv_units']+1)]
        self.assertEqual([(u.type,u.phantom) for u in state.temporary_units],temporary)
        self.assertEqual(state.highest_hatched,old._p('gv_本回合孵化的价值最高的单位'))
        self.assertEqual(state.war_brothers, [old._p('gv_战火xd')[i] for i in range(2)])
        for timing, actual in (('本',state.operations),('上',state.previous_operations)):
            expected = old._p('gv_玩家' + timing + '回合商店阶段操作计数器')
            for name, field in (('enter','lv_进场卡牌次数'),('refresh','lv_刷新次数'),('triple','lv_三连次数')):
                self.assertEqual(actual[name], old._field(expected,field), timing + '.' + field)
        self.assertEqual(state.last_choice_id, old._p('gv_最新创建的选择对话框索引'))

    def enter_fixture(self, template, slot):
        self.old.runtime.call('gf_EnterACardToABlankPosition', 1, template, slot, True)
        self.new._enter_card(template, slot)

    def resource_fixture(self, name, value):
        self.old._setp(name, value)
        self.new.state.player[name] = value

    def initialize(self, seed):
        old_obs, _ = self.old.reset(seed)
        new_obs, _ = self.new.reset(seed)
        assert_observation(self, new_obs, old_obs)
        self.compare_state()

    def step_pair(self, action):
        if isinstance(action, Action):
            action = self.old.actions.index(type(self.old.actions[0])(**dataclasses.asdict(action)))
        old_result = self.old.step(action)
        native_action = Action(**dataclasses.asdict(self.old.actions[action]))
        new_result = self.new.step(native_action)
        self.compare_state()
        assert_observation(self, new_result[0], old_result[0])
        self.assertEqual(new_result[1:4], old_result[1:4])
        for key in ('round_scores', 'objective', 'packs', 'steps', 'combat_simulated',
                    'other_players_simulated', 'map_script_sha256', 'rule_fixes', 'reward_provided'):
            self.assertEqual(new_result[4][key], old_result[4][key], key)
        self.compare_state()

    def test_empty_board_random_economy_fifteen_rounds_twelve_seeds(self):
        """Buy/play are outside this test's scope; legal masks still include them."""
        for seed in (0, 1, 2, 7, 17, 29, 41, 101, 123, 999, 31337, 20261010):
            with self.subTest(seed=seed):
                self.initialize(seed)
                chooser = random.Random(seed ^ 0x54455354)
                while not self.new.state.done:
                    choices = [i for i, action in enumerate(self.new.actions)
                               if action.kind in ('end_turn', 'freeze', 'refresh', 'upgrade_tavern')
                               and self.new.action_mask()[i]]
                    self.step_pair(chooser.choice(choices))
                self.assertEqual(self.new.state.round, 16)

    def test_random_legal_complete_episodes_twenty_four_seeds(self):
        """Every legal action is eligible, including buys, upgrades and choices."""
        seeds = (0,1,2,3,4,5,7,11,17,23,29,41,61,101,123,257,999,
                 4096,31337,65537,20261008,20261009,20261010,20261011)
        for seed in seeds:
            with self.subTest(seed=seed):
                self.initialize(seed)
                chooser = random.Random(seed ^ 0x524546)
                while not self.new.state.done:
                    legal = np.flatnonzero(self.new.observe()['mask']).tolist()
                    self.assertTrue(legal, 'No legal action before round 16: seed {} step {}'.format(seed, self.new.state.steps))
                    self.step_pair(self.new.actions[chooser.choice(legal)])
                self.assertEqual(self.new.state.round, 16)
                self.assertEqual(len(self.new.state.round_scores), 16)

    def test_reserve_and_sale_retain_pool_and_snapshot(self):
        self.initialize(17)
        self.step_pair(14)
        saved = self.new.get_state()
        self.step_pair(0)
        self.step_pair(47)  # sell reserve slot 1
        actual, replay = self.new.observe(), self.new.replay_state()
        self.new.set_state(saved)
        self.new.step(0)
        self.new.step(47)
        assert_observation(self, self.new.observe(), actual)
        restored = NativeEconomy()
        assert_observation(self, restored.restore_replay(replay), actual)

    def test_swarm_vanguard_purchase_and_round_end_through_fifteen(self):
        self.initialize(17)
        self.step_pair(6)  # shop slot 3: template 23
        for _ in range(15):
            self.step_pair(0)
        self.assertGreater(self.new.objective(), 0)
        self.assertEqual(len(self.new.state.board[1].units), 43)

    def test_mission_own_entry_precedes_later_entry_and_payout_is_once(self):
        self.initialize(7)
        # Focused fixture entry, independently executed in the two engines.
        for template_id, slot in ((1, 1), (23, 2), (23, 3)):
            self.old.runtime.call('gf_EnterACardToABlankPosition', 1, template_id, slot, True)
            self.new._enter_card(template_id, slot)
            assert_observation(self, self.new.observe(), self.old.observe())
            self.compare_state()
        self.assertEqual(self.new.state.board[1].custom[7], 3)
        self.assertEqual(self.new.state.player['gv_玩家的晶体矿数'], 4)
        self.step_pair(0)
        self.step_pair(20)

    def test_reserve_then_play_preserves_enter_events_and_price(self):
        self.initialize(17)
        for action in (14, 41, 0, 20):
            self.step_pair(action)

    def test_hunter_sale_discards_first_draw_and_returns_unselected_option(self):
        for reserve in (False, True):
            with self.subTest(reserve=reserve):
                self.initialize(17)
                self.step_pair(12 if reserve else 4)
                self.step_pair(47 if reserve else 20)
                self.assertEqual(len(self.new.state.choices[0].templates), 2)
                self.step_pair(95)  # choose option 1
                self.assertFalse(self.new.state.choices)

    def test_queries_failures_and_interrupts_preserve_state_and_rng(self):
        self.initialize(17)
        saved = self.new.get_state()
        before = self.new.observe()
        for _ in range(5):
            self.new.observe()
            self.new.action_mask()
        self.assertEqual(saved, self.new.get_state())
        for action in (-1, 217, 53):
            with self.assertRaises(InvalidAction):
                self.new.step(action)
            self.assertEqual(saved, self.new.get_state())
        original = self.new._apply
        for error in (RuntimeError('injected'), KeyboardInterrupt()):
            def fail(action):
                original(action)
                raise error
            with patch.object(self.new, '_apply', fail):
                with self.assertRaises(type(error)):
                    self.new.step(1)
            self.assertEqual(saved, self.new.get_state())
            assert_observation(self, self.new.observe(), before)

    def test_upgrade_creation_failure_rolls_back_gas_and_rng_without_simplifying_mask(self):
        self.new.reset(17)
        for action in (6, 0, 0):
            self.new.step(action)
        saved = self.new.get_state()
        self.assertTrue(self.new.action_mask()[27])
        with patch('sc2shop.native.upgrades.draw_options', side_effect=RuntimeError('after gas deduction')):
            with self.assertRaises(RuntimeError):
                self.new.step(27)
        self.assertEqual(saved, self.new.get_state())

    def test_triple_purchase_and_reserve_play_keep_instance_and_gold_round_effect(self):
        for reserve in (False, True):
            with self.subTest(reserve=reserve):
                self.initialize(17)
                if reserve:
                    self.step_pair(14)
                self.enter_fixture(23, 2)
                self.enter_fixture(23, 5)
                instance = self.new.state.board[2].instance_id
                self.step_pair(41 if reserve else 6)
                self.assertIsNone(self.new.state.board[5])
                self.assertTrue(self.new.state.board[2].gold)
                self.assertEqual(self.new.state.board[2].instance_id, instance)
                self.assertEqual(len(self.new.state.board[2].units), 26)
                self.assertEqual(len(self.new.state.choices[0].rows), 4)
                self.step_pair(98)  # Select the triple's bonus upgrade.
                self.step_pair(0)
                self.assertEqual(len(self.new.state.board[2].units), 30)
                self.step_pair(21)  # Golden sale returns three pool copies.

    def test_all_initialized_upgrades_apply_and_settle_one_round(self):
        from sc2shop.native.upgrades import add
        for upgrade in range(1, 41):
            with self.subTest(upgrade=upgrade):
                self.initialize(17)
                self.enter_fixture(23, 1)
                self.old.runtime.call('gf_为玩家的上场卡牌添加升级', 1, 1, upgrade, True)
                add(self.new, 1, upgrade)
                assert_observation(self, self.new.observe(), self.old.observe())
                self.compare_state()
                self.step_pair(0)

    def test_triple_every_eligible_template_with_discovery_and_gold_settlement(self):
        for template, definition in self.new.rules.templates.items():
            if definition.identity in (3, 8):
                continue
            with self.subTest(template=template):
                self.initialize(0 if template == 108 else 17)
                for slot in (2,5):
                    if template in (75,78,80):
                        # Focus the triple operation: these entry effects eat
                        # or replace an existing copy before two can coexist.
                        self.old.runtime.call('gf_EnterACardToABlankPosition',1,template,slot,False)
                        from sc2shop.native.state import Card
                        self.new.state.board[slot] = Card.from_template(definition,slot)
                        self.new.state.next_board_id += 1
                        self.new.state.board[slot].instance_id = self.new.state.next_board_id
                        self.new.state.player['gv_玩家的上一个新场上卡牌当时的位置'] = slot
                    else:
                        self.enter_fixture(template,slot)
                        self.drain_modal_fixture()
                self.resource_fixture('gv_玩家的晶体矿数',20)
                self.old.runtime.call('gf_设置商品模板',1,1,template,0)
                self.new._set_good(1,template)
                self.assertTrue(self.new._triple_possible(template))
                self.step_pair(4)
                self.assertEqual(self.new.state.player['gv_玩家三连次数'],1)
                self.drain_modal_fixture()
                native_call = self.old.runtime.host.call
                def cosmetics(name,*args):
                    if name == 'RegionGetCenter': return (0.,0.)
                    if name == 'UnitCreateEffectPoint': return None
                    return native_call(name,*args)
                with patch.object(self.old.runtime.host,'call',cosmetics):
                    self.step_pair(0)
                    self.drain_modal_fixture()

    def test_fusion_retains_composed_aura_and_unit_traits(self):
        from sc2shop.native.events import grant_units
        from sc2shop.native.upgrades import add
        for first, second in ((2,23),(23,48),(23,100),(2,77),(23,86),(23,140),(2,146)):
            with self.subTest(first=first,second=second):
                self.initialize(17)
                for template,slot in ((first,1),(second,5),(34,2),(74,7)):
                    self.enter_fixture(template,slot)
                    self.drain_modal_fixture()
                for kind in ('Pylon','VoidPylon'):
                    self.old.runtime.call('gf_为玩家上场卡牌添加单位',1,5,kind,2,0,False)
                    grant_units(self.new,5,kind,2)
                self.enter_fixture(89,3)
                self.step_pair(34)
                self.step_pair(38)
                self.drain_modal_fixture()
                self.compare_state()
                for _ in range(2):
                    self.step_pair(0)
                    self.drain_modal_fixture()
                if self.new.state.board[1]:
                    self.step_pair(20)
                    self.drain_modal_fixture()

    def test_phantoms_morphs_unit_capacity_and_economic_upgrades(self):
        from sc2shop.native.events import grant_units
        from sc2shop.native.production import change_addon
        from sc2shop.native.upgrades import add
        for upgrade in (0,1,15,25,26,38):
            with self.subTest(upgrade=upgrade):
                self.initialize(17)
                for template,slot in ((12,1),(16,2),(48,3),(23,5),(126,7)):
                    self.enter_fixture(template,slot)
                    self.drain_modal_fixture()
                for kind,quantity,phantom in (('VikingFighter',3,False),('VikingAssault',2,False),
                                                ('VikingFighter',3,True),('SiegeTankSieged',2,False),
                                                ('MatriarchDNAPickup',3,True),('Roach',3,True)):
                    self.old.runtime.call('gf_为玩家上场卡牌添加单位',1,1,kind,quantity,0,phantom)
                    grant_units(self.new,1,kind,quantity,phantom)
                if upgrade:
                    self.old.runtime.call('gf_为玩家的上场卡牌添加升级',1,1,upgrade,True)
                    add(self.new,1,upgrade)
                self.old.runtime.call('gf_为玩家卡牌更改挂件',1,2,'TechReactor',True)
                change_addon(self.new,2,'TechReactor',True)
                self.compare_state()
                self.old.runtime.call('gf_为玩家上场卡牌添加单位',1,1,'Marine',-1,0,False)
                grant_units(self.new,1,'Marine',-1)
                self.compare_state()
                saved = self.new.get_state()
                self.new.set_state(saved)
                self.step_pair(0)
                self.drain_modal_fixture()

    def test_upgrade_option_order_repeated_choices_decline_and_snapshots(self):
        for seed in (0, 1, 2, 7, 17, 29, 41, 101, 123, 999):
            with self.subTest(seed=seed):
                self.initialize(seed)
                self.enter_fixture(23, 1)
                self.resource_fixture('gv_玩家的瓦斯上限', 20)
                self.resource_fixture('gv_玩家的瓦斯数', 20)
                for _ in range(3):
                    self.step_pair(27)
                    saved = self.new.get_state()
                    before = self.new.observe()
                    for _ in range(3):
                        assert_observation(self, self.new.observe(), before)
                        self.assertEqual(saved, self.new.get_state())
                    self.step_pair(95)
                self.step_pair(27)
                self.step_pair(127)  # Upgrade footer, without selecting an option.

    def test_bad_snapshot_validation_is_atomic_and_config_is_checked(self):
        self.initialize(17)
        saved = self.new.get_state()
        bad = dataclasses.replace(saved, state=dataclasses.replace(saved.state, round=16))
        with self.assertRaises(ValueError):
            self.new.set_state(bad)
        self.assertEqual(saved, self.new.get_state())
        with self.assertRaises(ValueError):
            self.new.set_state(dataclasses.replace(saved, rng=('bad',)))
        self.assertEqual(saved, self.new.get_state())
        with self.assertRaises(ValueError):
            NativeEconomy(scale=1.).set_state(saved)

    def test_snapshot_hidden_rewards_variants_and_recycled_choices(self):
        import copy
        from sc2shop.native.state import CardRules
        self.initialize(17)
        self.enter_fixture(127,3)
        self.step_pair(22)
        self.step_pair(95)
        saved = self.new.get_state()
        self.assertTrue(saved.state.greedy_data)
        old_saved = self.old.get_state()
        self.step_pair(0)
        settled = self.new.get_state()
        self.new.set_state(saved)
        self.old.set_state(old_saved)
        self.step_pair(0)
        self.assertEqual(settled,self.new.get_state())
        for corruption in ('pool_indices','reward_kind','roles','unit'):
            with self.subTest(corruption=corruption):
                bad = dataclasses.replace(settled,state=copy.deepcopy(settled.state))
                if corruption == 'pool_indices': bad.state.reward_indices[0] = bad.state.reward_indices[1]
                elif corruption == 'reward_kind':
                    bad.state.round_end_rewards[0] = dataclasses.replace(bad.state.round_end_rewards[0],kind='unknown')
                elif corruption == 'roles':
                    self.new._enter_card(23,1)
                    settled = self.new.get_state()
                    bad = dataclasses.replace(settled,state=copy.deepcopy(settled.state))
                    bad.state.board[1].rules = (CardRules(23,(99,)),)
                else: bad.state.board[1].units[0].type = 'MissingNativeUnitMetadata_ForRegression'
                with self.assertRaises(ValueError): self.new.set_state(bad)
                self.assertEqual(settled,self.new.get_state())

    def test_target_position_overlay_cancel_empty_and_snapshot(self):
        self.initialize(7)
        self.enter_fixture(1, 1)
        self.enter_fixture(109, 2)
        assert_observation(self, self.new.observe(), self.old.observe())
        self.compare_state()
        self.old._setp('gv_选择场上位置效果触发器', None)
        self.old.runtime.call('gf_StartSelectPosition', 1, 0, False, '', '7', 0)
        self.new._start_position_selection(0, (7,))
        assert_observation(self, self.new.observe(), self.old.observe())
        saved = self.new.get_state()
        with self.assertRaises(InvalidAction):
            self.new.step(Action('choice_button'))
        self.assertEqual(saved, self.new.get_state())
        self.step_pair(40)
        saved = self.new.get_state()
        self.step_pair(34)
        actual = self.new.get_state()
        self.new.set_state(saved)
        self.new.step(34)
        self.assertEqual(actual, self.new.get_state())
        self.initialize(17)
        before = self.new.rng.getstate()
        self.enter_fixture(109, 1)
        self.assertEqual(before, self.new.rng.getstate())
        assert_observation(self, self.new.observe(), self.old.observe())
        self.compare_state()
        self.enter_fixture(109, 2)
        self.step_pair(127)

    def test_target_queued_requests_and_rng_rollback(self):
        self.initialize(17)
        for template, slot in ((23, 1), (109, 2), (109, 3)):
            self.enter_fixture(template, slot)
        assert_observation(self, self.new.observe(), self.old.observe())
        self.compare_state()
        saved = self.new.get_state()
        original = self.new._finish_target
        def interrupted(slot=None):
            original(slot)
            raise RuntimeError('after target RNG draw and queue transition')
        with patch.object(self.new, '_finish_target', interrupted):
            with self.assertRaises(RuntimeError):
                self.new.step(34)
        self.assertEqual(saved, self.new.get_state())
        self.step_pair(34)
        self.step_pair(34)

    def test_no_calls_to_old_environment_during_native_execution(self):
        with patch('sc2shop.source.SourceRuntime.__init__', side_effect=AssertionError('old runtime called')):
            native = NativeEconomy()
            native.reset(1024)
            for _ in range(15):
                native.step(0)
            self.assertTrue(native.state.done)

    def test_native_runs_with_all_legacy_imports_blocked(self):
        root = str(Path(__file__).resolve().parents[2])
        script = '''
import importlib.abc
import random
import sys
sys.path.insert(0, sys.argv[1])
blocked = {'sc2shop.galaxy', 'sc2shop.env', 'sc2shop.source', 'sc2shop.host',
           'sc2shop.catalog', 'sc2shop.presentation', 'sc2shop.rule_fixes', 'sc2shop.rl'}
class BlockLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in blocked:
            raise ImportError('Legacy import forbidden: ' + fullname)
sys.meta_path.insert(0, BlockLegacy())
from sc2shop.native.environment import NativeEconomy
env = NativeEconomy()
for seed in (0,1,2,3,4,5,7,11,17,23,29,41,61,101,123,257,999,4096,31337,65537,20261008,20261009,20261010,20261011):
    env.reset(seed)
    chooser = random.Random(seed ^ 0x524546)
    while not env.state.done:
        env.step(chooser.choice([i for i,legal in enumerate(env.action_mask()) if legal]))
    assert env.state.round == 15
assert not blocked.intersection(sys.modules)
'''
        subprocess.run([sys.executable, '-I', '-c', script, root], check=True,
                       capture_output=True, text=True)

    def test_choice_failure_restores_pending_options_and_counters(self):
        self.new.reset(17)
        self.new.step(4)
        self.new.step(20)
        for slot in range(9, 15):
            self.new._set_good(slot, 23)
        saved = self.new.get_state()
        with patch.object(self.new, '_receive_card', side_effect=RuntimeError('injected receive failure')):
            with self.assertRaises(RuntimeError):
                self.new.step(Action('choose', 1))
        self.assertEqual(saved, self.new.get_state())

    def test_discover_capacity_and_empty_options_preserve_rng_and_pool(self):
        for tier, count in ((2,31),(7,1)):
            with self.subTest(tier=tier,count=count):
                self.initialize(17)
                self.resource_fixture('gv_玩家的酒馆等级',tier)
                self.old.runtime.set('gv_奖励效果_玩家',1)
                for _ in range(count):
                    self.old.runtime.call('gt_奖励触发器_获得当前酒馆等级的卡牌_Func',True,True)
                    self.new.discover_tier(tier)
                    self.compare_state()
                assert_observation(self,self.new.observe(),self.old.observe())
                saved = self.new.get_state()
                self.new.set_state(saved)
                self.assertEqual(saved,self.new.get_state())

    def test_handwritten_card_entries_rounds_sales_against_oracle(self):
        from sc2shop.native.events import HANDLERS as HANDWRITTEN
        for template in HANDWRITTEN:
            if self.new.rules.templates[template].identity == 3:
                continue
            with self.subTest(template=template):
                self.initialize(0 if template == 108 else 17)
                self.enter_fixture(template, 3)
                self.compare_state()
                assert_observation(self, self.new.observe(), self.old.observe())
                # The oracle lacks two display-only nuke natives. This fixture
                # shim has no game-state writes and consumes no game RNG.
                native_call = self.old.runtime.host.call
                def fixture_native(name, *args):
                    if name == 'RegionGetCenter':
                        return (0., 0.)
                    if name == 'UnitCreateEffectPoint':
                        return None
                    return native_call(name, *args)
                with patch.object(self.old.runtime.host, 'call', fixture_native):
                    for _ in range(2):
                        while self.new.state.choices:
                            self.step_pair(95)
                        self.step_pair(0)
                while self.new.state.choices:
                    self.step_pair(95)
                if self.new.state.board[3]:
                    self.step_pair(22)

    def drain_modal_fixture(self):
        for _ in range(100):
            if self.new.state.choices:
                self.step_pair(95)
            elif self.new.state.selection or self.new.state.target:
                self.step_pair(127)
            else:
                return
        self.fail('Fixture modal events failed to settle')

    def test_golden_card_self_entries_rounds_sales_against_oracle(self):
        from sc2shop.native.events import Event, EventKind, HANDLERS
        from sc2shop.native.state import CardRules
        for template in HANDLERS:
            if self.new.rules.templates[template].identity == 3:
                continue
            with self.subTest(template=template):
                self.initialize(0 if template == 108 else 17)
                self.enter_fixture(template, 3)
                self.drain_modal_fixture()
                if not self.new.state.board[3]:
                    continue  # Self-consuming entry was covered before gold.
                card = self.new.state.board[3]
                expected = self.old._p('gv_cards_of_players')[3]
                expected['lv_evolved'] = card.gold = True
                expected['lv_specialString'] = card.effect_text = self.new.rules.templates[template].data['lv_specialString']
                card.rules = (CardRules(template),)
                card.behavior = 'template'
                self.old.runtime.call('gf_卡牌自身进场特效检验', 1, 3, True)
                self.new.events.emit(Event(EventKind.SELF_ENTER, 3), slots=(3,))
                self.compare_state()
                assert_observation(self, self.new.observe(), self.old.observe())
                native_call = self.old.runtime.host.call
                def cosmetic_native(name, *args):
                    if name == 'RegionGetCenter':
                        return (0., 0.)
                    if name == 'UnitCreateEffectPoint':
                        return None
                    return native_call(name, *args)
                with patch.object(self.old.runtime.host, 'call', cosmetic_native):
                    for _ in range(2):
                        self.drain_modal_fixture()
                        self.step_pair(0)
                self.drain_modal_fixture()
                if self.new.state.board[3]:
                    self.step_pair(22)

    def test_deployment_purchase_play_inserts_right_or_left_with_sacrifice(self):
        from sc2shop.native.upgrades import add
        for reserve in (False, True):
            for slot in (1, 7):
                with self.subTest(reserve=reserve, slot=slot):
                    self.initialize(17)
                    self.enter_fixture(23, slot)
                    self.old.runtime.call('gf_为玩家的上场卡牌添加升级', 1, slot, 1, True)
                    add(self.new, slot, 1)
                    self.resource_fixture('gv_玩家的晶体矿数', 10)
                    self.old.runtime.call('gf_设置商品模板', 1, 1, 68, 0)
                    self.new._set_good(1, 68)
                    self.compare_state()
                    if reserve:
                        self.step_pair(12)
                    self.step_pair(41 if reserve else 4)
                    self.step_pair(33 + slot)
                    self.assertEqual(self.new.state.board[slot].template_id, 68)
                    self.step_pair(0)
                    self.step_pair(19 + slot)

    def test_miner_replacement_sacrifice_and_warp_sale_events(self):
        from sc2shop.native.upgrades import add
        for template, upgrade, race in ((67,25,None), (23,1,None), (23,15,2), (23,15,None), (109,38,3)):
            with self.subTest(template=template, upgrade=upgrade, receiver=race):
                self.initialize(17)
                self.enter_fixture(template, 1)
                if race is not None:
                    self.enter_fixture(23, 2)
                    self.old._p('gv_cards_of_players')[2]['lv_race'] = race
                    self.new.state.board[2].race = race
                    if self.new.state.target:
                        self.step_pair(127)
                self.resource_fixture('gv_玩家的瓦斯数', 4)
                self.old.runtime.call('gf_为玩家的上场卡牌添加升级', 1, 1, upgrade, True)
                add(self.new, 1, upgrade)
                self.step_pair(20)

    def test_compact_native_actions_preserve_nonhero_semantics(self):
        self.initialize(17)
        self.assertEqual(len(self.new.actions), 88)
        self.assertFalse(any(a.kind == 'swap' for a in self.new.actions))
        native = [dataclasses.asdict(a) for a in self.new.actions if a.kind != 'hero_skill']
        oracle = [dataclasses.asdict(a) for a in self.old.actions if a.kind not in ('hero_skill', 'swap')]
        self.assertEqual(native, oracle)

    def test_targeted_card_effects_and_fusion_with_live_receivers(self):
        from sc2shop.native.upgrades import add
        for template in (70,72,89,111,112,113,137):
            with self.subTest(template=template):
                self.initialize(17)
                self.enter_fixture(2, 1)
                self.enter_fixture(23, 5)
                self.old.runtime.call('gf_为玩家的上场卡牌添加升级', 1, 1, 2, True)
                add(self.new, 1, 2)
                if template == 111:
                    from sc2shop.native.mechanics import project
                    self.old.runtime.call('gf_为玩家卡牌添加虚空投影', 1, 1)
                    project(self.new, 1)
                self.resource_fixture('gv_玩家的瓦斯数', 4)
                self.resource_fixture('gv_玩家的晶体矿数', 10)
                self.enter_fixture(template, 3)
                if template == 72:
                    self.step_pair(22)
                if template == 137:
                    self.step_pair(96)
                self.compare_state()
                assert_observation(self, self.new.observe(), self.old.observe())
                self.assertIsNotNone(self.new.state.target)
                saved = self.new.get_state()
                self.step_pair(34)
                if template == 89:
                    self.step_pair(38)
                self.drain_modal_fixture()
                self.step_pair(0)
                self.new.set_state(saved)
                self.assertEqual(saved, self.new.get_state())

    def test_all_auxiliary_cards_deploy_and_settle_with_other_cards(self):
        for template in range(154,161):
            with self.subTest(template=template):
                self.initialize(17)
                self.enter_fixture(1 if template == 159 else 2, 1)
                self.enter_fixture(23, 3)
                self.enter_fixture(45, 5)
                self.resource_fixture('gv_玩家的酒馆等级',5)
                self.resource_fixture('gv_玩家的晶体矿数',10)
                self.old.runtime.call('gf_设置商品模板', 1, 1, template, 0)
                self.new._set_good(1,template)
                self.step_pair(4)
                self.step_pair(34)
                self.drain_modal_fixture()
                self.step_pair(0)
                if self.new.state.board[1]:
                    self.step_pair(20)

    def test_auxiliary_reentry_choices_survive_removal_of_origin(self):
        cases = [(86,(1,),False),(86,(2,),False),(86,(1,),True),
                 (137,(1,),False),(137,(2,),False),(140,(1,),False),(140,(2,),False),
                 (143,(1,),False),(143,(2,),False),(146,(1,1),False),
                 (146,(2,1),False),(146,(3,1),False),(146,(4,1),False),(146,(1,),True)]
        for template, selections, gold in cases:
            with self.subTest(template=template,selections=selections,gold=gold):
                self.initialize(17)
                self.enter_fixture(23, 5)
                self.enter_fixture(template, 1)
                self.drain_modal_fixture()
                self.resource_fixture('gv_玩家的晶体矿数', 10)
                # A triple resets variant text before reentry. Use a fresh
                # template behavior to exercise the same pending callback.
                from sc2shop.native.state import CardRules
                self.new.state.board[1].rules = (CardRules(template),)
                self.new.state.board[1].effect_text = self.new.rules.templates[template].data['lv_specialString']
                self.old._p('gv_cards_of_players')[1]['lv_specialString'] = self.new.state.board[1].effect_text
                self.old._p('gv_cards_of_players')[1]['lv_evolved'] = gold
                self.new.state.board[1].gold = gold
                self.old.runtime.call('gf_设置商品模板', 1, 1, 157, 0)
                self.new._set_good(1, 157)
                self.step_pair(4)
                self.step_pair(34)
                saved = self.new.get_state()
                for selection in selections:
                    self.step_pair(94+selection)
                self.drain_modal_fixture()
                retired = self.new.state.retired_cards[1]
                expected = self.old._p('gv_cards_of_players')[1]
                self.assertEqual(retired.scalars(),[expected[k] for k in self.old.schema['card_scalars']])
                self.assertEqual([(u.type,u.phantom) for u in retired.units],
                                 [(expected['lv_unitType'][i],expected['lv_unitType2'][i]) for i in range(1,expected['lv_units']+1)])
                self.step_pair(0)
                self.new.set_state(saved)
                self.assertEqual(saved, self.new.get_state())

    def test_pending_variant_overwrites_replacement_slot_effect(self):
        # Galaxy callbacks keep the slot reference after its occupant changes.
        # Reproduce both Niadra -> academy branches of the saved failure.
        for template, selections in ((143, (1,)), (143, (2,))):
            with self.subTest(template=template, selections=selections):
                self.initialize(17)
                for slot in (1, 2, 3, 7):
                    self.enter_fixture(21, slot)
                self.enter_fixture(13, 4)
                self.enter_fixture(template, 5)
                self.resource_fixture('gv_当前定点部署的商店位置索引', -1)
                self.old.runtime.call('gf_开始定点部署', 1, 72, False)
                self.new._begin_deployment(72)
                self.assertTrue(self.old._p('gv_抑制选择对话框显示'))
                self.assertEqual({a.kind for a in self.new.legal_actions()}, {'position'})
                self.step_pair(Action('position', 1))
                self.assertEqual(self.new.state.board[6].template_id, 143)
                self.assertEqual(self.new.state.choices[0].linked, 5)
                for selection in selections:
                    self.step_pair(94 + selection)
                self.assertEqual(self.new.state.board[5].template_id, 13)
                self.assertIn(template, [r.template for r in self.new.state.board[5].rules])
                self.step_pair(0)

    def test_all_pending_slot_callbacks_match_map_state(self):
        # Compare actual map state, RNG and counters. The old policy
        # observation has a separately versioned power feature; it is not the
        # structured-v2 production policy contract tested by this regression.
        def step(action):
            if isinstance(action, int):
                action = Action('choose', action)
            old_action = type(self.old.actions[0])(**dataclasses.asdict(action))
            expected = self.old.step(self.old.actions.index(old_action))
            actual = self.new.step(action)
            self.compare_state(compare_scores=False)
            self.assertEqual(actual[2:4], expected[2:4])

        cases = [(t, (v,), gold) for t in (86, 140, 143) for v in (1, 2)
                 for gold in (False, True)]
        cases += [(146, (a, b), False) for a in range(1, 5) for b in range(1, 4)]
        cases += [(146, (1,), True), (137, (1,), False), (137, (2,), False)]
        for template, selections, gold in cases:
            with self.subTest(template=template, selections=selections, gold=gold):
                self.initialize(17)
                # This differential targets the map's economy transitions;
                # shaped reward uses a newer native-only scoring revision.
                self.old.shaping = self.new.shaping = False
                for slot in (1, 2, 3, 7):
                    self.enter_fixture(21, slot)
                self.enter_fixture(13, 4)
                self.enter_fixture(template, 5)
                self.old._p('gv_cards_of_players')[4]['lv_evolved'] = gold
                self.new.state.board[4].gold = gold
                self.resource_fixture('gv_当前定点部署的商店位置索引', -1)
                self.old.runtime.call('gf_开始定点部署', 1, 72, False)
                self.new._begin_deployment(72)
                step(Action('position', 1))
                self.assertEqual(self.new.state.board[6].template_id, template)
                self.assertEqual(self.new.state.choices[0].linked, 5)
                for selection in selections:
                    step(selection)
                pending_steps = 0
                while self.new.state.choices or self.new.state.target or self.new.state.selection:
                    step(self.new.legal_actions()[0])
                    pending_steps += 1
                    self.assertLess(pending_steps, 20)
                step(Action('end_turn'))

    def test_pending_branch_after_real_fusion_matches_map(self):
        # Batch entry leaves a branch menu queued while Nagito's position
        # targets take priority. Only normal position/choose actions follow.
        def step(action):
            old_action = type(self.old.actions[0])(**dataclasses.asdict(action))
            self.assertIn(action, self.new.legal_actions())
            old_result = self.old.step(self.old.actions.index(old_action))
            new_result = self.new.step(action)
            self.compare_state(compare_scores=False)
            self.assertEqual(old_result[2:4], new_result[2:4])

        cases = [(143, 13, (1,)), (143, 13, (2,)),
                 (140, 23, (1,)), (140, 23, (2,)),
                 (86, 13, (1,)), (86, 13, (2,))]
        cases += [(146, 13, (a, b)) for a in range(1, 5) for b in range(1, 4)]
        for template, partner, selections in cases:
            with self.subTest(template=template, selections=selections):
                self.initialize(17)
                self.old.shaping = self.new.shaping = False
                self.enter_fixture(partner, 1)
                self.enter_fixture(template, 2)
                self.enter_fixture(89, 3)
                self.assertTrue(self.new.state.choices)
                self.assertTrue(self.new.state.target)
                step(Action('position', 2))
                step(Action('position', 1))
                card = self.new.state.board[2]
                self.assertEqual([r.template for r in card.rules], [template, partner])
                self.assertEqual(card.identity, 8)
                for selection in selections:
                    step(Action('choose', selection))
                self.assertNotIn(partner, [r.template for r in card.rules])
                # Production/event consequences must agree, not only labels.
                step(Action('end_turn'))

    def test_council_replacement_and_append_callback_boundaries(self):
        from sc2shop.native import choices
        from sc2shop.native.state import CardChoice, CardRules, ChoiceOption
        cases = [('gold', (CardRules(13),), 0),
                 ('d', (CardRules(13), CardRules(62)), 3),
                 ('dd', (CardRules(13),), 3),
                 ('dd', (CardRules(146, (3,)),), 3),
                 ('dd', (CardRules(146, (3,)), CardRules(13)), 2)]
        for mode, roles, value in cases:
            with self.subTest(mode=mode, roles=roles, value=value):
                self.initialize(17)
                self.enter_fixture(13, 1)
                card = self.new.state.board[1]
                text = ''.join(self.new.rules.generated['replacement_display_text'][
                    '146_' + str(role.variant[0])] if role.variant else
                    self.new.rules.templates[role.template].data['lv_specialString'] for role in roles)
                card.rules, card.effect_text = roles, text
                self.old._p('gv_cards_of_players')[1]['lv_specialString'] = text
                self.old._setp('gv_多次抉择变量', 1)
                self.new.state.player['gv_多次抉择变量'] = 1
                for name, setting in [('玩家', 1), ('关联值', 1), ('选项值', value),
                                      ('选项值字符串', mode)]:
                    self.old.runtime.set('gv_选择对话框触发' + name, setting)
                callback = 'gt_响应奖励触发器_战争议会' + ('金色' if mode == 'gold' else '') + '_Func'
                self.old.runtime.call(callback, False, True)
                choice = CardChoice(1, 1, (), linked=1, role_template=146, role_index=7)
                choices.complete(self.new, choice, ChoiceOption(0, value, value_string=mode))
                expected = self.old._p('gv_cards_of_players')[1]
                self.assertEqual(card.scalars(), [expected[k] for k in self.old.schema['card_scalars']])
                self.assertEqual(card.effect_text, expected['lv_specialString'])
                self.assertEqual([(u.type, u.phantom) for u in card.units],
                    [(expected['lv_unitType'][i], expected['lv_unitType2'][i])
                     for i in range(1, expected['lv_units'] + 1)])
                self.assertEqual(self.new.rng.getstate(), self.old.runtime.host.rng.getstate())
                from sc2shop.native.validation import validate_state
                validate_state(self.new.state, self.new.rules)

    def test_generated_choices_every_variant_with_event_partners(self):
        cases = [(86,(1,)), (86,(2,)), (140,(1,)), (140,(2,)),
                 (143,(1,)), (143,(2,))]
        cases += [(146,(first,second)) for first in range(1,5) for second in range(1,4)]
        for template, selections in cases:
            with self.subTest(template=template,selections=selections):
                self.initialize(17)
                self.enter_fixture(2,1)
                self.enter_fixture(23,2)
                self.enter_fixture(47,4)
                self.enter_fixture(7,5)
                self.enter_fixture(48,6)
                self.enter_fixture(50,7)
                self.enter_fixture(template,3)
                for selection in selections:
                    self.step_pair(94+selection)
                self.step_pair(0)
                self.step_pair(20)
                self.drain_modal_fixture()
                if self.new.state.board[4]:
                    self.step_pair(23)  # Protoss sale exercises council option 3.
                    self.drain_modal_fixture()
                self.step_pair(0)
                if self.new.state.board[3]:
                    self.step_pair(22)

    def test_each_card_with_neighbors_power_and_event_partners(self):
        from sc2shop.native.events import HANDLERS
        from sc2shop.native.events import grant_units
        for template in HANDLERS:
            if self.new.rules.templates[template].identity == 3:
                continue
            with self.subTest(template=template):
                self.initialize(0 if template == 108 else 17)
                for partner, slot in ((7,1),(48,2),(34,3),(44,5),(21,6),(126,7)):
                    self.enter_fixture(partner,slot)
                for slot in (2,7):
                    self.old.runtime.call('gf_为玩家上场卡牌添加单位',1,slot,'Pylon',3,0,False)
                    grant_units(self.new,slot,'Pylon',3)
                self.resource_fixture('gv_玩家的酒馆等级',6)
                self.resource_fixture('gv_玩家的瓦斯数',8)
                self.resource_fixture('gv_玩家的晶体矿数',10)
                self.enter_fixture(template,4)
                self.drain_modal_fixture()
                self.compare_state()
                native_call = self.old.runtime.host.call
                def cosmetic_native(name,*args):
                    if name == 'RegionGetCenter':
                        return (0.,0.)
                    if name == 'UnitCreateEffectPoint':
                        return None
                    return native_call(name,*args)
                with patch.object(self.old.runtime.host,'call',cosmetic_native):
                    for _ in range(2):
                        self.step_pair(0)
                        self.drain_modal_fixture()
                if self.new.state.board[4]:
                    self.step_pair(23)
                    self.drain_modal_fixture()

    def test_each_card_with_active_group_mass_and_lab_conditions(self):
        from sc2shop.native.events import HANDLERS, grant_units, Event, EventKind
        from sc2shop.native.state import CardRules
        groups = {0:(3,12,16,17,19,21), 1:(26,29,34,44,37,38),
                  2:(48,51,64,57,60,66), 3:(7,48,34,44,21,126)}
        for gold in (False,True):
            for template in getattr(self, 'diagnostic_templates', HANDLERS):
                if self.new.rules.templates[template].identity == 3:
                    continue
                with self.subTest(template=template,gold=gold):
                    self.initialize(0 if template == 108 else 17)
                    partners = groups[self.new.rules.templates[template].race]
                    for partner,slot in zip(partners,(1,2,3,5,6,7)):
                        self.enter_fixture(partner,slot)
                        self.drain_modal_fixture()
                    for slot in (3,5):
                        self.old.runtime.call('gf_为玩家上场卡牌添加单位',1,slot,'Pylon',8,0,False)
                        grant_units(self.new,slot,'Pylon',8)
                        self.old.runtime.call('gf_为玩家上场卡牌添加单位',1,slot,'TechLab',3,0,False)
                        grant_units(self.new,slot,'TechLab',3)
                    self.resource_fixture('gv_玩家的酒馆等级',6)
                    self.resource_fixture('gv_玩家的瓦斯数',8)
                    self.resource_fixture('gv_玩家的晶体矿数',10)
                    self.enter_fixture(template,4)
                    self.drain_modal_fixture()
                    card = self.new.state.board[4]
                    if gold and card:
                        expected = self.old._p('gv_cards_of_players')[4]
                        card.gold = expected['lv_evolved'] = True
                        card.effect_text = expected['lv_specialString'] = self.new.rules.templates[template].data['lv_specialString']
                        card.rules,card.behavior = (CardRules(template),),'template'
                        self.old.runtime.call('gf_卡牌自身进场特效检验',1,4,True)
                        self.new.events.emit(Event(EventKind.SELF_ENTER,4),slots=(4,))
                        self.drain_modal_fixture()
                    self.compare_state()
                    native_call = self.old.runtime.host.call
                    def cosmetic_native(name,*args):
                        if name == 'RegionGetCenter': return (0.,0.)
                        if name == 'UnitCreateEffectPoint': return None
                        return native_call(name,*args)
                    with patch.object(self.old.runtime.host,'call',cosmetic_native):
                        for _ in range(2):
                            self.step_pair(0)
                            self.drain_modal_fixture()
                    if self.new.state.board[4]:
                        self.step_pair(23)
                        self.drain_modal_fixture()
