"""Current map hero 49: deterministic passive consumption and no active action."""
import json
import pytest
import torch
from unittest.mock import patch
from sc2shop.native import heroes, hero_zagara
from sc2shop.native.state import Card, CardRules, Unit, Action
from sc2shop.rl.native_environment import NativeTrainingEnv
from sc2shop.rl.native_snapshot import encode, decode


def fixture(count=6):
    # Mechanic diagnostics explicitly enable the implemented but paused hero.
    with patch.object(heroes,'DISABLED_NAMES',()):
        env=NativeTrainingEnv(hero='扎加拉',freeze_end_turn=False)
    env.reset(19)
    for slot in range(1,count+1):
        env.pool.take_template(2)
        env.state.board[slot]=Card.from_template(env.rules.templates[2],slot)
        c=env.state.board[slot];c.units=[Unit('Marine')]*slot;c.rules=()
        c.instance_id=slot
    return env


@pytest.mark.parametrize('count',[0,5,6,7])
def test_threshold_and_sequential_extremes(count):
    env=fixture(count);before=env.state.player['gv_玩家的晶体矿数']
    hero_zagara.round_start(env)
    assert [s for s in range(1,8) if env.state.board[s]] == (list(range(2,count)) if count>=6 else list(range(1,count+1)))
    assert env.state.player['gv_玩家的晶体矿数']==before+(12 if count>=6 else 0)
    assert Action('hero_skill') not in env.legal_actions()
    assert heroes.IDS['扎加拉']==64 and heroes.IDS['执政官']==49


def test_ties_eggs_fusion_golden_pool_and_phantoms():
    env=fixture()
    for c in env.state.board[1:7]:c.units=[Unit('Marine')]
    env.state.board[1].gold=True
    env.state.board[1].rules=(CardRules(2),CardRules(23))
    env.state.board[2].template_id=-1
    env.state.board[2].units=[Unit('RaynorCommando',phantom=True)]
    # Egg has zero real economic value. High ties choose slot 1, low chooses egg.
    pool=env.pool.remaining[2]
    hero_zagara.round_start(env)
    assert env.state.board[1] is None and env.state.board[2] is None
    assert env.pool.remaining[2]==pool+3


def test_sacrifice_value_and_restore_and_real_round_boundary():
    env=fixture()
    env.state.positions['gv_献祭卡牌额外资源'][2]=10000
    snapshot=decode(json.loads(json.dumps(encode(env.get_state()))))
    env.set_state(snapshot)
    env.step(Action('end_turn'))
    assert env.state.round==2
    assert env.state.board[2] is None and env.state.board[1] is None
    assert env.state.positions['gv_献祭卡牌额外资源'][2]==0
    assert env.state.operations['sell']==0


def test_weights_append_only_and_expanded_map_contract():
    from sc2shop.gpu.hero_scope import prepare_hero_slots,validate_model_scope,hero_mask
    from sc2shop.gpu.tables import compile_tables
    from sc2shop.gpu.structured_policy import make_policy
    from sc2shop.gpu.hero_memories import ENCODING
    from scripts.map_policy.entity.contract import validate
    tables=compile_tables();ids=list(map(int,tables.arrays['policy_unit_ids']))
    model=make_policy(1378,len(tables.units)+1,128,'entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-1',32,63)
    before=model.state_dict()
    checkpoint,audit=prepare_hero_slots(dict(model=before,architecture=dict(kind='gpu-entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-1',
        hero_count=63,token_width=32,width=128,count_unit_ids=ids,observation_encoding=ENCODING)))
    for name,value in before.items():
        torch.testing.assert_close(value,checkpoint['model'][name][:64] if name=='hero.weight' else checkpoint['model'][name],rtol=0,atol=0)
    assert not checkpoint['model']['hero.weight'][64].count_nonzero()
    assert validate(checkpoint)['heroes']==64 and audit['new_optimizer_and_worlds']
    validate_model_scope(checkpoint['model'],{})
    with pytest.raises(ValueError):validate_model_scope(before,{'hero':'扎加拉'})
    with pytest.raises(ValueError,match='temporarily disabled'):hero_mask({'hero':'扎加拉'})
    assert hero_mask({})==(1<<63)-1
    expanded=make_policy(1378,len(tables.units)+1,128,checkpoint['architecture']['kind'][4:],32,64)
    expanded.load_state_dict(checkpoint['model'])
    f=torch.zeros(3,1378);f[:,1]=torch.log1p(torch.tensor([1.,49.,63.]))*.2
    t=torch.zeros(3,459+len(ids)+316,dtype=torch.int32)
    u=torch.zeros(3,7*len(ids)+20,dtype=torch.uint8);mask=torch.ones(3,65,dtype=torch.bool)
    for a,b in zip(model(f,t,u,mask),expanded(f,t,u,mask)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    f[:,1]=torch.log1p(torch.tensor(64.))*.2
    logits,value=expanded(f,t,u,mask)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    (logits.sum()+value.sum()).backward()
    assert expanded.hero.weight.grad[64].abs().sum()>0


def test_map_registry_keeps_zagara_identity_but_disables_selection(tmp_path):
    from sc2shop.galaxy import Program,VM
    from scripts.map_policy.entity.heroes63 import hero_registry
    for count in (63,64):
        path=tmp_path/f'registry{count}.galaxy';path.write_text(hero_registry(count),encoding='utf8')
        vm=VM(Program(path),None);values={}
        vm.overrides.update(DataTableSetInt=lambda scope,key,value:values.__setitem__(key,value),
                            DataTableSetBool=lambda scope,key,value:values.__setitem__(key,value))
        vm.call('N5RegisterHeroes63')
        assert values.get('N4/enabled/49',False) is False
        if count==64:assert values['N4/hero/49']==64 and 'N4/test-hero/63' not in values
