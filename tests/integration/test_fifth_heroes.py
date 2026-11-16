"""Four map-derived hero rules through public actions, observations and saves."""
import json
from collections import Counter

import numpy as np
import pytest
from unittest.mock import patch

from sc2shop.native import heroes
from sc2shop.native.environment import NativeEconomy
from sc2shop.native.heroes_fifth import DISCOUNTS, NAMES, ORACLE_PAGES
from sc2shop.native.state import Action, InvalidAction
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.native_snapshot import encode, decode


def env(hero):
    e = NativeTrainingEnv(hero=hero)
    e.reset(17)
    return e


def stock(e, slot=1, template=2):
    e._clear_good(slot, return_to_pool=True)
    e.pool.take_template(template)
    e._set_good(slot, template)


def restore(e):
    snapshot = decode(json.loads(json.dumps(encode(e.get_state()))))
    actual = e.observe()
    e.set_state(snapshot)
    for key in actual:
        if key == 'sequences':
            for a,b in zip(actual[key], e.observe()[key]):np.testing.assert_array_equal(a,b)
        else:np.testing.assert_array_equal(actual[key], e.observe()[key])


def test_hero_ids_append_and_input_shapes_stay_fixed():
    assert len(heroes.NAMES)==64 and len(heroes.SUPPORTED_NAMES)==63
    assert [heroes.IDS[h] for h in NAMES]==[45,46,47,48]
    e=env('航母')
    assert e.schema['version']==16 and len(e.schema['hero_features'])==65
    tokens=e.schema['structured_tokens'];offset=tokens.index('choice:hero_oracle')
    assert tokens[offset:offset+2]==['choice:hero_oracle','memory:aldaris_discounts']


def test_core_refills_matching_race_and_refunds_only_actual_purchases():
    e=env('母舰核心');stock(e)
    original=e.state.shop_ids[1]
    e.state.player['gv_玩家的晶体矿数']=10
    e.step(Action('hero_skill'))
    e.step(Action('reserve',1))
    assert e.state.player['gv_玩家的晶体矿数']==8
    assert e.state.shop[9]==2 and e.state.shop_ids[1]>original
    assert e.rules.templates[e.state.shop[1]].race==e.rules.templates[2].race
    assert e.rules.templates[e.state.shop[1]].tier<=e.state.player['gv_玩家的酒馆等级']
    replacement=e.state.shop_ids[1]
    e.step(Action('play',1))
    assert e.state.shop_ids[1]==replacement and e.state.player['gv_玩家的晶体矿数']==8
    restore(e)
    e.step(Action('end_turn'))
    assert e.state.hero_state['progress']==0 and e.state.hero_state['used']==1
    assert Action('hero_skill') not in e.legal_actions()


def test_core_waits_for_targeted_deployment_before_replenishing_and_refunding():
    from sc2shop.native.mechanics import TARGETED
    e=env('母舰核心')
    template=next(t for t in TARGETED if e.rules.templates[t].identity!=3)
    stock(e,template=template);e.state.player['gv_玩家的晶体矿数']=10
    e.step(Action('hero_skill'))
    e.step(Action('buy',1))
    assert e.state.selection is not None
    assert e.state.shop[1]==0 and e.state.player['gv_玩家的晶体矿数']==7
    restore(e)
    e.step(e.legal_actions()[0])
    assert e.state.shop[1]>0 and e.state.player['gv_玩家的晶体矿数']==8


def test_core_entry_effects_resolve_before_the_post_purchase_refill_guard():
    e=env('母舰核心');stock(e)
    e.state.player['gv_玩家的晶体矿数']=10;e.step(Action('hero_skill'))
    enter=e._enter_card
    def entry(template,slot):
        assert e.state.shop[1]==0 and e.state.player['gv_玩家的晶体矿数']==7
        enter(template,slot)
        # Simulate an entry callback that filled the cleared slot. The map's
        # explicit nonempty-slot guard then skips BOTH refund and replacement.
        e._set_good(1,2)
    with patch.object(e,'_enter_card',side_effect=entry):e.step(Action('buy',1))
    assert e.state.player['gv_玩家的晶体矿数']==7 and e.state.shop[1]==2


def test_aldaris_discount_is_per_good_and_shared_by_masks_prices_and_payment():
    e=env('阿尔达瑞斯');stock(e,1);stock(e,2)
    e.step(Action('freeze'));e.step(Action('end_turn'))
    assert e.purchase_price(2,shop_slot=1)==e.purchase_price(2,triple=True,shop_slot=1)==2
    stock(e,2)
    assert e.purchase_price(2,shop_slot=2)==3
    columns=[e.schema['card_features'].index(k) for k in ('shop_purchase_price','shop_triple_price')]
    np.testing.assert_allclose(np.expm1(e.observe()['cards'][0,columns]),[2,2],rtol=1e-6)
    np.testing.assert_allclose(np.expm1(e.observe()['cards'][1,columns]),[3,3],rtol=1e-6)
    context=e.observe()['context']
    assert e.encoder.ids['memory:aldaris_discounts'] in context[:,0]
    restore(e)
    e.state.player['gv_玩家的晶体矿数']=2
    assert Action('reserve',1) in e.legal_actions() and Action('reserve',2) not in e.legal_actions()
    e.step(Action('reserve',1))
    assert e.state.player['gv_玩家的晶体矿数']==0 and not e.state.hero_state[DISCOUNTS[0]]


def test_aldaris_refill_and_refresh_cannot_inherit_old_slot_discount():
    e=env('阿尔达瑞斯');stock(e)
    e.step(Action('freeze'));e.step(Action('end_turn'))
    e.state.player['gv_玩家的晶体矿数']=10
    e.step(Action('refresh'))
    assert not any(e.state.hero_state[k] for k in DISCOUNTS)
    assert Action('hero_skill') not in e.legal_actions()
    restore(e)


@pytest.mark.parametrize('page', [0, 1])
def test_oracle_must_choose_on_either_page_and_can_only_activate_once(page):
    e=env('先知')
    assert e.state.player['gv_卡牌的升级数量的当前上限']==6
    for _ in range(9):
        e.state.board[1]=None;e._enter_card(2,1)
    instance=e.state.board[1].instance_id
    assert instance>7
    e.step(Action('hero_skill'));restore(e)
    e.step(Action('position',1));restore(e)
    assert [r.value for r in e.state.choices[0].rows[:3]]==list(ORACLE_PAGES[0])
    if page:
        e.step(Action('choose',4));restore(e)
        assert [r.value for r in e.state.choices[0].rows]==list(ORACLE_PAGES[1])
    assert e.encoder.linked_slot(e.state,e.state.choices[0])==1
    cancel=Action('choice_button')
    assert cancel in NativeEconomy.legal_actions(e)
    assert cancel not in e.legal_actions()
    with pytest.raises(InvalidAction):
        e.step(cancel)
    e.step(Action('choose',1))
    assert ORACLE_PAGES[page][0] in e.state.board[1].upgrades and e.state.board[1].instance_id==instance
    e.step(Action('end_turn'))
    assert Action('hero_skill') not in e.legal_actions()


def test_oracle_upgrade_refund_once_per_round_does_not_spend_the_active_skill():
    e=env('先知');e._enter_card(2,1)
    e.state.player['gv_玩家的瓦斯数']=3
    e.step(Action('upgrade_card',1));e.step(Action('choice_button'))
    assert e.state.player['gv_玩家的瓦斯数']==3
    assert e.state.hero_state['progress']==0 and not e.state.hero_state['used']
    restore(e)
    e.step(Action('upgrade_card',1));e.step(Action('choice_button'))
    assert e.state.player['gv_玩家的瓦斯数']==2
    e.step(Action('end_turn'))
    assert e.state.hero_state['progress']==1


def test_carrier_discount_is_once_per_game_and_does_not_discount_later_tiers():
    e=env('航母');p=e.state.player
    p['gv_玩家的升级费用']=4
    e.step(Action('hero_skill'))
    assert p['gv_玩家的升级费用']==0 and Action('hero_skill') not in e.legal_actions()
    restore(e);p=e.state.player
    e.step(Action('upgrade_tavern'))
    assert p['gv_玩家的升级费用']==7
    e.step(Action('end_turn'))
    assert Action('hero_skill') not in e.legal_actions()


def test_oracle_sixth_upgrade_and_no_target_after_capacity_is_reached():
    e=env('先知');e._enter_card(2,1)
    e.state.board[1].upgrades=[5,6,7,8,9]
    e.step(Action('hero_skill'));e.step(Action('position',1));e.step(Action('choose',1))
    assert len(e.state.board[1].upgrades)==6 and 4 in e.state.board[1].upgrades
    restore(e)
    e.state.hero_state['used']=0
    assert Action('hero_skill') not in e.legal_actions()


def test_core_overload_refund_precedes_an_empty_pool_draw():
    e=env('母舰核心');stock(e);e.state.player['gv_玩家的晶体矿数']=10
    e.step(Action('hero_skill'))
    with patch.object(e.pool,'draw',return_value=0):e.step(Action('reserve',1))
    assert e.state.shop[1]==0 and e.state.player['gv_玩家的晶体矿数']==8
