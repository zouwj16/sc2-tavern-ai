import json
import numpy as np
import pytest

from sc2shop.native.state import Action,Unit
from sc2shop.native import heroes
from sc2shop.native.heroes_sixth import NAMES,MAP_IDS,battle_upgrades
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.native_snapshot import encode,decode


def env(hero):
    e=NativeTrainingEnv(hero=hero,freeze_end_turn=False,turn_action_limit=100)
    e.reset(17)
    return e


def stock(e,template=2,slot=1):
    e._clear_good(slot,return_to_pool=True)
    e.pool.take_template(template);e._set_good(slot,template)


def restore(e):
    state=decode(json.loads(json.dumps(encode(e.get_state()))))
    before=e.observe();e.set_state(state);after=e.observe()
    for key in before:
        if key=='sequences':
            for a,b in zip(before[key],after[key]):np.testing.assert_array_equal(a,b)
        else:np.testing.assert_array_equal(before[key],after[key])


def test_registered_current_ids_and_append_only_model_ids():
    assert len(heroes.SUPPORTED_NAMES)==63 and len(heroes.NAMES)==64 and heroes.IDS['执政官']==49
    assert [heroes.IDS[n] for n in NAMES]==list(range(50,64))
    assert dict(zip(NAMES,MAP_IDS))['爆虫']==87
    assert dict(zip(NAMES,MAP_IDS))['泽拉图']==80
    assert dict(zip(NAMES,MAP_IDS))['亚顿之矛']==71


def test_baneling_two_cards_triple_and_reduces_cap_without_empty_slot_effects():
    e=env('爆虫');e._enter_card(2,1);stock(e)
    e.state.player['gv_玩家的晶体矿数']=20
    e.state.player['gv_玩家的晶体矿上限']=8
    assert e._triple_possible(2)
    e.step(Action('buy',1))
    assert e.state.board[1].gold and sum(c is not None for c in e.state.board)==1
    assert e.state.player['gv_玩家的晶体矿上限']==5 and e.state.board[0] is None
    assert Action('hero_skill') not in e.legal_actions()
    restore(e)


def test_science_records_units_and_capacity_and_has_two_separate_round_uses():
    e=env('科学球');e._enter_card(2,1)
    assert e.state.hero_units==['Marine']
    e.step(Action('hero_skill'))
    c=e.state.board[2]
    assert c.name=='观察样本' and [u.type for u in c.units]==['Marine']
    assert e.state.hero_state['science_uses']==1
    assert Action('hero_skill') not in e.legal_actions()
    restore(e);e.step(Action('end_turn'))
    assert Action('hero_skill') in e.legal_actions()
    e.step(Action('hero_skill'))
    assert e.state.hero_state['science_uses']==0
    restore(e)


def test_ravager_consumes_charge_and_never_opens_cancel_or_returns_to_activation():
    e=env('破坏者');e._enter_card(23,1)
    e.step(Action('hero_skill'));assert e.legal_actions()==[Action('position',1)]
    restore(e);n=len(e.state.board[1].units);e.step(Action('position',1))
    assert len(e.state.board[1].units)==n+2 and e.state.hero_state['ravager_charges']==0
    assert Action('hero_skill') not in e.legal_actions()


def test_alarak_needs_a_different_donor_and_consumes_supplicants():
    e=env('阿拉纳克');e._enter_card(2,1);e._enter_card(23,2)
    e.state.board[2].units += [Unit('Supplicant') for _ in range(4)]
    e.step(Action('hero_skill'));assert e.legal_actions()==[Action('position',1)]
    e.step(Action('position',1))
    assert e.state.board[2] is None and not any(u.type=='Supplicant' for u in e.state.board[1].units)
    assert Action('hero_skill') not in e.legal_actions()


def test_medivac_exact_inventory_purchase_resets_and_decline_refunds_once():
    e=env('医疗运输机');stock(e)
    e.step(Action('hero_skill'));restore(e);e.step(Action('choose',1))
    assert e.state.hero_stock==[2] and e.state.hero_state['used']==1
    e.step(Action('end_turn'))
    assert e.state.choices[0].purpose=='hero_medivac_buy'
    paid=e.state.player['gv_玩家的晶体矿数'];restore(e)
    e.step(Action('choice_button'))
    assert e.state.player['gv_玩家的晶体矿数']==paid+2 and e.state.hero_stock==[2]
    assert not e.state.choices


def test_infested_shop_waits_tier_plus_one_and_board_has_no_extra_cooldown():
    e=env('易爆感染体');stock(e)
    e.step(Action('hero_skill'));e.step(Action('choose',1));e.step(Action('choose',1))
    assert e.state.hero_state['infested_cooldown']==1
    e.step(Action('end_turn'));assert Action('hero_skill') not in e.legal_actions()
    e.step(Action('end_turn'));assert Action('hero_skill') in e.legal_actions()


def test_adun_unaffordable_refresh_chain_has_a_single_terminal_exit():
    e=env('亚顿之矛')
    e.state.hero_catalog=[(3,11,30)]*50
    e.state.player['gv_玩家的瓦斯数']=1
    e.step(Action('hero_skill'))
    assert e.legal_actions()==[Action('choose',6)]
    e.step(Action('choose',6));restore(e)
    assert e.legal_actions()==[Action('choose',1)]
    e.step(Action('choose',1));assert not e.state.choices
    assert Action('hero_skill') not in e.legal_actions()


def test_ghost_mode_cannot_oscillate_in_one_round():
    e=env('幽灵');e.step(Action('hero_skill'))
    assert battle_upgrades(e.state)==(3,) and Action('hero_skill') not in e.legal_actions()
    e.step(Action('end_turn'));assert Action('hero_skill') in e.legal_actions()


def test_outlaw_missions_are_card_local_and_progress_to_next_stage_before_rewards():
    e=env('泰凯斯');assert e.state.board[1].behavior=='outlaw'
    e.state.player['gv_玩家的晶体矿数']=100
    for _ in range(4):e.step(Action('refresh'))
    c=e.state.board[1]
    assert c.custom5==2 and c.tier==2 and any(u.type=='Reactor' for u in c.units)
    e._enter_card(23,2);e._enter_card(23,3)
    assert c.custom5==3 and c.tier==3
    restore(e)


def test_covert_ops_completes_the_current_outlaw_mission():
    from sc2shop.native.auxiliary import deploy
    e=env('泰凯斯');c=e.state.board[1]
    deploy(e,159,1)
    assert c.custom5==2 and c.tier==2 and any(u.type=='Spectre' for u in c.units)
    deploy(e,159,1)
    assert c.custom5==3 and c.tier==3


def test_thor_replaces_effect_not_identity_and_cannot_reopen_until_upgrade():
    e=env('雷神');e._enter_card(2,1);c=e.state.board[1]
    original=(c.template_id,c.name,list(c.units));c.custom[0]=77
    e.step(Action('hero_skill'));assert e.legal_actions()==[Action('position',1)]
    e.step(Action('position',1));choice=e.state.choices[0];selected=choice.options[0].value
    e.step(Action('choose',1))
    assert (c.template_id,c.name,c.units)==original and c.rules[0].template==selected
    assert c.custom[0]!=77 and e.state.hero_state['used']==1
    assert Action('hero_skill') not in e.legal_actions()


def test_overlord_reinforcements_are_typed_and_clear_next_round():
    from sc2shop.gpu.hero_memories import rows
    from sc2shop.gpu.tables import compile_tables
    e=env('王虫');e._enter_card(2,1);sold=e.state.board[1];e.step(Action('hero_skill'))
    e.step(Action('sell',1))
    expected=2*len(sold.units)
    assert expected>0 and len(e.state.temporary_units)==expected
    assert rows(e.state,compile_tables()).sum()==expected
    restore(e);e.step(Action('end_turn'))
    assert not e.state.temporary_units


def test_hybrid_pairs_equal_tiers_across_races_only():
    from sc2shop.native.heroes_sixth import round_end
    e=env('混合体')
    for s in (1,2,3):
        e._enter_card(2,s);e.state.board[s].tier=1
    e.state.board[3].race=1
    round_end(e)
    assert sum(u.type=='HybridReaver' for c in e.state.board if c for u in c.units)==1


def test_zeratul_streak_reward_and_round_reset_are_observed():
    from sc2shop.native.heroes_sixth import entered,round_start
    e=env('泽拉图');e._enter_card(2,1);c=e.state.board[1];c.tier=3
    for _ in range(3):entered(e,1)
    assert e.state.hero_state['zeratul_done0']==1 and e.state.hero_state['zeratul_required']==5
    assert battle_upgrades(e.state)==(11,) and e.state.choices
    e.state.hero_state['zeratul_streak']=2;round_start(e)
    assert e.state.hero_state['zeratul_streak']==0


@pytest.mark.parametrize('hero',NAMES)
def test_one_complete_public_action_episode_and_roundtrip(hero):
    import random
    e=env(hero);rng=random.Random(4)
    for step in range(600):
        if e.state.done:break
        actions=e.legal_actions();assert actions
        skill=Action('hero_skill')
        e.step(skill if skill in actions and rng.random()<.65 else rng.choice(actions))
        if step%80==0:restore(e)
    assert e.state.done
