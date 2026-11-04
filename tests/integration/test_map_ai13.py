"""AI+13 mechanisms: fixed examples independent of the CUDA implementation."""
from collections import Counter
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.native.state import Action, Unit
from sc2shop.native.events import Event, EventKind
from sc2shop.native import heroes, protoss, zerg, champions, dark


def env(hero=''):
    e=NativeTrainingEnv(hero=hero,freeze_end_turn=False,turn_action_limit=50)
    e.reset(17)
    return e


def test_ai13_static_units_and_identity():
    from sc2shop.native.rules import load_rules
    r=load_rules()
    assert Counter(r.templates[13].data['lv_unitType']['values'].values())==dict(WarHound=4,VikingAssault=3,TechLab=1)
    assert Counter(r.templates[18].data['lv_unitType']['values'].values())==dict(ThorAP2=3,WarHoundElite=2,TechLab=1)
    assert Counter(r.templates[89].data['lv_unitType']['values'].values())==dict(OrbitalStrikesArchon=1,Archon2=4)
    assert r.templates[94].race==0 and r.schema['adun_offer_rows']==5


def test_science_reuses_sample_on_full_board():
    e=env('科学球');e._enter_card(2,1);e.step(Action('hero_skill'))
    sample=e.state.board[2]
    for s in range(3,8):e._enter_card(2,s)
    e.step(Action('end_turn'))
    assert Action('hero_skill') in e.legal_actions()
    before=len(sample.units);records=len(e.state.hero_units)
    e.step(Action('hero_skill'))
    assert e.state.board[2] is sample and len(sample.units)==before+records


def test_hatchery_sale_selects_nonhero_nonmassive_highest_and_completes():
    e=env();e._enter_card(34,1);e._enter_card(2,2)
    e._enter_card(23,3);e.state.board[3].units=[]
    e.state.board[2].units=[Unit('Marine'),Unit('WarHound'),Unit('Thor'),Unit('RaynorCommando')]
    e.step(Action('sell',1))
    assert e.legal_actions()==[Action('position',2)]
    e.step(Action('position',2))
    assert e.state.target is None
    assert not any(u.type=='WarHound' for u in e.state.board[2].units)
    assert [u.type for u in e.state.board[3].units]==['WarHound']
    assert any(u.type=='Thor' for u in e.state.board[2].units)
    assert any(u.type=='RaynorCommando' for u in e.state.board[2].units)


def test_legion_energy_threshold_is_six_not_mass_five():
    e=env();e._enter_card(60,1);e._enter_card(2,2)
    e.state.board[1].units=[Unit('Pylon') for _ in range(6)]
    e.state.board[2].units=[Unit('Marine') for _ in range(6)]
    protoss.purifier_legion(e,1,Event(EventKind.ROUND_END,1))
    assert sum(u.type=='WarPig' for u in e.state.board[2].units)==1
    e.state.board[1].units.append(Unit('Pylon'))
    protoss.purifier_legion(e,1,Event(EventKind.ROUND_END,1))
    assert sum(u.type=='WarPig' for u in e.state.board[2].units)==2


def test_projection_sets_three_layers_and_2030_produces_ten():
    e=env();e._enter_card(79,1);e._enter_card(2,2)
    e.state.board[1].custom6=7
    dark.soy_milk(e,1,Event(EventKind.SELF_ENTER,1))
    assert all(c.custom6==3 and c.unit_type3 for c in e.state.board[1:] if c)
    e._enter_card(94,3)
    champions.waiting_2030(e,3,Event(EventKind.ROUND_END,3))
    assert sum(u.type=='NowadaysMarine' for u in e.state.board[3].units)==10


def test_mira_floor_forge_cap_and_evolution_carryover():
    e=env('米拉');e.state.hero_state['mira_tier']=1;heroes.round_start(e)
    assert e.state.hero_state['mira_tier']==1
    e=env('锻炉');e.state.hero_state['forge_points']=998;e._enter_card(2,1)
    e.step(Action('sell',1));assert e.state.hero_state['forge_points']==999
    e=env('进化腔');assert e.state.hero_state['evolution_free']==1
    e.step(Action('end_turn'));assert e.state.hero_state['evolution_free']==2
    e.step(Action('end_turn'));assert e.state.hero_state['evolution_free']==2


def test_adun_fifth_offer_persists_in_snapshot_and_integer_memory():
    from sc2shop.gpu.hero_memories import rows, STOCK
    from sc2shop.gpu.tables import compile_tables
    e=env('亚顿之矛');t=compile_tables()
    assert len(e.state.hero_offers)==5
    before=e.get_state();e.set_state(before)
    memory=rows(e.state,t)
    assert memory[-3:].tolist()==list(e.state.hero_catalog[e.state.hero_offers[4]])
    assert len(memory)==len(t.arrays['policy_unit_ids'])+STOCK+15


def test_starport_range_bonus_and_supplemental_draw_weights():
    from sc2shop.native.hero_combat import bonus
    from sc2shop.native.range_buffs import added_range
    from sc2shop.native.rules import load_rules
    e=env('星港');e._enter_card(2,1);card=e.state.board[1]
    card.units=[Unit('Marine'),Unit('VikingFighter')];card.upgrades=[]
    assert bonus(e,card)==.1*e.rules.reward_unit_values['VikingFighter']
    assert added_range(e,card,'VikingFighter',{})==1
    assert added_range(e,card,'Marine',{})==0
    card.upgrades=[5]
    assert added_range(e,card,'Marine',{5:1})==1
    counts=Counter(load_rules().generated['random_unit_types'])
    assert counts['NowadaysMarine']==1
    assert counts['InfestedTerranCampaign']==counts['InfestedTerranCampaignElite']==counts['InfestedAbomination']==1
