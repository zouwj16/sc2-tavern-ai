import copy
import numpy as np

from sc2shop.native.live_rules import empty_plan,normalize,effective
from sc2shop.native.rules import load_rules
from sc2shop.gpu.score_tables import card_reward_factors


def test_card_factors_use_template_race_and_override_precedence():
    rules=load_rules()
    races=dict(terran=1.,protoss=.9,zerg=.8,neutral=.7)
    terran=next(i for i,t in rules.templates.items() if t.race==0)
    factors=card_reward_factors(rules,races,{str(terran):.6})
    assert len(factors)==rules.schema['pool_size']+4
    assert factors[terran]==np.float32(.6)
    np.testing.assert_allclose(factors[-4:],[1.,.8,.9,.7])
    for id,template in rules.templates.items():
        if id!=terran:assert factors[id]==factors[rules.schema['pool_size']+template.race]


def test_permanent_factors_survive_initial_plan_temporary_fade_and_public_eval():
    from sc2shop.gpu.live_control import initial_plan,supported_plan
    from sc2shop.rl.evaluation_scoring import permanent_scoring
    rules=load_rules();plan=empty_plan()
    plan['permanent']['card_race_multipliers']={'zerg':.8}
    plan['temporary']=[dict(id='boost',start_update=0,end_update=10,fade_updates=10,card_race_multipliers={'zerg':.4})]
    plan=normalize(plan,rules);supported_plan(plan)
    live,_=effective(plan,5,rules);ended,_=effective(plan,10,rules)
    assert abs(live['card_race_multipliers']['zerg']-.6)<1e-7
    assert ended['card_race_multipliers']=={'zerg':.8}
    profile=dict(live_rules_effective=ended,round_score_weights=[1.]*15)
    restored,_=effective(normalize(initial_plan(profile),rules),0,rules)
    assert restored['card_race_multipliers']=={'zerg':.8}
    original=copy.deepcopy(profile)
    assert 'card_race_multipliers' not in permanent_scoring(profile)['live_rules_effective']
    assert profile==original


def test_rollout_slices_are_aligned_without_changing_logical_shapes():
    import torch
    from sc2shop.gpu.runtime import DeviceStorage
    for batch in (8,16):
        env=DeviceStorage.__new__(DeviceStorage)
        env.batch=batch;env.state=torch.empty(0);env.feature_count=1378;env.template_count=699
        env.observed_units=1707;env.dense_counts=True;env.unit_encoding='rich-countdense-menu-roles-rewards-heroes63'
        for tensor,width in zip(env.allocate_observation((3,)),(1378,699,1707,65)):
            assert tensor.shape==(3,batch,width)
            for step in range(3):
                assert tensor[step].data_ptr()%16==0
                assert tensor[step].is_contiguous()
                tensor[step].fill_(step%2)
            flat=tensor.flatten(0,1)
            for step in range(3):assert bool((flat[step*batch:(step+1)*batch]==step%2).all())
            if batch==16:assert tensor.is_contiguous()
