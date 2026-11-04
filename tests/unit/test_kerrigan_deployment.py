import copy
from pathlib import Path

import pytest

from sc2shop.galaxy import Program, VM
from sc2shop.native.environment import NativeEconomy
from sc2shop.native.champions import kerrigan_deployment_slots
from sc2shop.native.state import Action, Card, InvalidAction, PositionSelection
from sc2shop.rl.backends import make_environment
from sc2shop.rl.native_environment import NativeTrainingEnv
from scripts.map_policy.v4.adapters.source import function_body

ROOT = Path(__file__).resolve().parents[2]


def prepare(env, occupied=(1, 2, 3, 4, 5), partners=(3,), queens=()):
    env.reset(17)
    env.state.board = [None] * 8
    for slot in occupied:
        card = Card.from_template(env.rules.templates[76 if slot in partners or slot in queens else 1], slot)
        card.instance_id = slot
        if slot in queens:
            card.subtype = env.rules.generated['queen']['subtype']
            card.behavior = 'queen'
        env.state.board[slot] = card
    env.state.next_board_id = 8
    env._begin_deployment(76)
    return env


@pytest.mark.parametrize('occupied,partners', [
    ((3,), (3,)), ((1,), (1,)), ((7,), (7,)),
    ((1, 2, 3, 4, 5), (3,)),
    ((1, 3, 4, 5, 6, 7), (3,)),  # Right side full: insertion shifts left.
    ((1, 2, 4, 5, 7), (2, 5)),
])
def test_mask_matches_actual_fusion_after_insertion(occupied, partners):
    env = prepare(NativeTrainingEnv(hero='雷诺'), occupied, partners)
    before = copy.deepcopy(env.state)
    rng = env.rng.getstate()
    allowed = {a.index for a in env.legal_actions()}
    actual = set()
    # Execute every original position independently, including masked ones,
    # to compare the restriction against the unchanged real fusion handler.
    for slot in range(1, 8):
        env.state = copy.deepcopy(before)
        env.rng.setstate(rng)
        env._deploy(before.selection, slot)
        if any(c and c.behavior == 'queen' for c in env.state.board):
            actual.add(slot)
    assert allowed == actual
    assert allowed
    env.state = copy.deepcopy(before)
    env.rng.setstate(rng)
    mask = env.observe()['mask']
    assert {env.actions[i].index for i, valid in enumerate(mask) if valid} == allowed
    assert env.state == before and env.rng.getstate() == rng
    illegal = next((slot for slot in range(1, 8) if slot not in allowed), None)
    if illegal:
        with pytest.raises(InvalidAction):
            env.step(env._action_ids[Action('position', illegal)])
    env.step(env._action_ids[Action('position', min(allowed))])
    assert any(c and c.behavior == 'queen' for c in env.state.board)


def test_no_partner_and_other_position_menus_keep_the_original_choices():
    env = prepare(NativeTrainingEnv(hero='雷诺'), (2, 4), (), (4,))
    assert len(env.legal_actions()) == 7  # An existing Queen is not a partner.
    env.state.board[2] = Card.from_template(env.rules.templates[76], 2)
    for selection in (PositionSelection((0, 1, 0, 2, 0, 0, 0, 0)),
                      PositionSelection((0, 1, 0, 2, 0, 0, 0, 0), 'deploy', 19)):
        env.state.selection = selection
        assert env.legal_actions() == [Action('position', 1), Action('position', 3)]


@pytest.mark.parametrize('kind,shop_slot', [('buy', 1), ('play', 9)])
def test_purchase_and_reserved_card_entry_both_use_the_restricted_positions(kind, shop_slot):
    env = prepare(NativeTrainingEnv(hero='雷诺'))
    env.state.selection = None
    env.state.shop[shop_slot] = 76
    env.state.shop_ids[shop_slot] = 1234
    env.state.player['gv_玩家的晶体矿数'] = 100
    env.step(env._action_ids[Action(kind, 1)])
    assert env.legal_actions() == [Action('position', 3), Action('position', 4)]
    env.state.selection = PositionSelection((0, 1, 1, 0, 2, 0, 0, 0), 'deploy', 76, shop_slot)
    assert env.legal_actions() == [Action('position', 4)]


@pytest.mark.parametrize('mode', ['economy', 'training', 'evaluation', 'live-distillation'])
def test_all_native_consumers_and_snapshot_restore_share_the_same_mask(mode):
    if mode == 'economy':
        env = NativeEconomy(hero='雷诺')
    else:
        config = dict(backend='native', hero='雷诺', live_rules_enabled=mode == 'live-distillation')
        if mode == 'evaluation':
            from sc2shop.rl.evaluation import evaluation_configuration
            config = evaluation_configuration({'config': config})
        env = make_environment(config)
    prepare(env)
    assert env.legal_actions() == [Action('position', 3), Action('position', 4)]
    saved = env.get_state()
    env.state.selection = None
    env.set_state(saved)
    assert env.legal_actions() == [Action('position', 3), Action('position', 4)]
    assert len(env.actions) == 88


@pytest.fixture(scope='module')
def galaxy(tmp_path_factory):
    source = (ROOT/'scripts/map_policy/v4/adapters/v13516.galaxy.in').read_text('utf8')
    functions = '\n'.join(function_body(source, name)[2] for name in
                          ('N4ModelTemplate', 'N4UnmergedKerrigan', 'N4KerriganDeploymentAllowed'))
    rules = NativeEconomy(hero='雷诺').rules
    functions = functions.replace('QUEEN_SUBTYPE', str(rules.generated['queen']['subtype']))
    functions = functions.replace('gv_定点部署中', 'deploying').replace('gv_部署卡牌模板索引', 'incoming')
    path = tmp_path_factory.mktemp('kerrigan')/'mask.galaxy'
    path.write_text('struct gs_CardObject { int lv_index; int lv_Identify2; };\n'
                    'gs_CardObject[2][8] gv_cards_of_players; int[301] n4_modelTemplate;\n'
                    'bool[2] deploying; int[2] incoming;\n' + functions, encoding='utf8')
    vm = VM(Program(path), None)
    vm.globals['n4_modelTemplate'][199] = 76  # Actual map template IDs may differ.
    vm.globals['n4_modelTemplate'][1] = 1
    vm.globals['deploying'][1] = True
    vm.globals['incoming'][1] = 199
    return vm


def test_galaxy_and_native_masks_match_for_every_board_occupancy(galaxy):
    env = NativeEconomy(hero='雷诺')
    env.reset(17)
    # Every non-full occupancy, each possible partner position, and edge slots.
    for bits in range(1, 127):
        occupied = [slot for slot in range(1, 8) if bits & (1 << (slot - 1))]
        for partner in occupied:
            env.state.board = [None] * 8
            for slot in range(1, 8):
                card = galaxy.globals['gv_cards_of_players'][1][slot]
                card['lv_index'] = 199 if slot == partner else 1 if slot in occupied else 0
                card['lv_Identify2'] = 0
                if slot in occupied:
                    env.state.board[slot] = Card.from_template(env.rules.templates[76 if slot == partner else 1], slot)
            expected = kerrigan_deployment_slots(env, list(range(1, 8)))
            actual = [slot for slot in range(1, 8) if galaxy.call('N4KerriganDeploymentAllowed', 1, slot)]
            assert actual == expected, (bits, partner, actual, expected)
    for slot in range(1, 8):
        galaxy.globals['gv_cards_of_players'][1][slot]['lv_index'] = 0
    card = galaxy.globals['gv_cards_of_players'][1][3]
    card['lv_index'] = 199
    card['lv_Identify2'] = env.rules.generated['queen']['subtype']
    assert all(galaxy.call('N4KerriganDeploymentAllowed', 1, slot) for slot in range(1, 8))
    card['lv_Identify2'] = 0
    galaxy.globals['incoming'][1] = 1
    assert all(galaxy.call('N4KerriganDeploymentAllowed', 1, slot) for slot in range(1, 8))
