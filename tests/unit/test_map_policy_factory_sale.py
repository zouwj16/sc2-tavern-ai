"""Execute the Galaxy mask against moved, protected and transformed cards."""
from pathlib import Path

from sc2shop.galaxy import Program, VM
from scripts.map_policy.v4.adapters.source import function_body


def test_sale_uses_behavior_and_preserves_native_cards(tmp_path):
    source = (Path(__file__).resolve().parents[2] /
              'scripts/map_policy/v4/adapters/v13516.galaxy.in').read_text('utf8')
    body = function_body(source, 'N4SaleAllowed')[2]
    for a, b in {'gv_cards_of_players':'cards', 'lv_index':'template_id',
                 'lv_evolved2':'protected', 'TOKEN("behavior:factory")':'6'}.items():
        body = body.replace(a, b)
    path = tmp_path / 'sale.galaxy'
    path.write_text('''struct Card { int template_id; bool protected; int behavior; bool known; };
Card[17][8] cards;
int n4_behavior;
bool N4DecodeCard (int player, structref<Card> card) {
    n4_behavior=card.behavior; return card.known;
}
''' + body, encoding='utf8')
    vm = VM(Program(path), None)
    for slot in range(1, 8):
        card = vm.globals['cards'][1][slot]
        def assign(**values):
            for key, value in values.items(): card[key] = value
        assign(template_id=123, protected=False, behavior=0, known=True)
        assert vm.call('N4SaleAllowed', 1, slot)
        # Behavior, not the source ID or the slot, controls factory prohibition.
        card['behavior'] = 6
        assert not vm.call('N4SaleAllowed', 1, slot)
        assign(template_id=-2, behavior=0)
        assert vm.call('N4SaleAllowed', 1, slot)
        card['protected'] = True
        assert not vm.call('N4SaleAllowed', 1, slot)
        assign(protected=False, known=False)
        assert not vm.call('N4SaleAllowed', 1, slot)
        assign(known=True, template_id=0)
        assert not vm.call('N4SaleAllowed', 1, slot)
    assert not vm.call('N4SaleAllowed', 1, 0)
    assert not vm.call('N4SaleAllowed', 1, 8)
    assert 'n4_mask[19+slot] = N4SaleAllowed(player,slot);' in source


def test_kerrigan_full_board_retains_first_native_exit(tmp_path):
    source = (Path(__file__).resolve().parents[2] /
              'scripts/map_policy/v4/adapters/v13516.galaxy.in').read_text('utf8')
    body = function_body(source, 'N4KerriganDeploymentAllowed')[2]
    for a, b in {'gv_cards_of_players':'cards', 'lv_index':'template_id',
                 'gv_定点部署中':'deploying', 'gv_部署卡牌模板索引':'deploy_template',
                 'gv_选择场上位置按钮设定':'buttons'}.items():
        body = body.replace(a, b)
    path = tmp_path / 'deploy.galaxy'
    path.write_text('''struct Card { int template_id; };
Card[17][8] cards; bool[17] deploying; int[17] deploy_template;
int[17][8] buttons;
int N4ModelTemplate (int actual) { return actual; }
bool N4UnmergedKerrigan (int player, int slot) { return slot==4; }
''' + body, encoding='utf8')
    vm = VM(Program(path), None); g = vm.globals
    g['deploying'][1] = True; g['deploy_template'][1] = 76
    for slot in range(1, 8):
        g['cards'][1][slot]['template_id'] = 1
        g['buttons'][1][slot] = int(slot in (3, 6, 7))
    assert [s for s in range(1, 8) if vm.call('N4KerriganDeploymentAllowed', 1, s)] == [3]
    for slot in range(1, 8): g['buttons'][1][slot] = 0
    assert not any(vm.call('N4KerriganDeploymentAllowed', 1, s) for s in range(1, 8))
