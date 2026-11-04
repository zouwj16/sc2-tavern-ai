"""Explicit, runtime-local corrections for source rule boundary cases.

The extracted map and shared parsed Program remain unchanged. These are
documented simulator corrections, not guesses about invalid native semantics.
"""
from .galaxy import Parser

APPLIED_FIXES = ('warp_empty_receiver_v1', 'empty_unit_grant_v1', 'war_mobilization_custom_card_star_v1',
                 'empty_template_unit_draw_v1')


def install(runtime):
    # Copy Center can request a biological, nonhero, nonspecial unit from a
    # template containing none. Match the neighboring random-unit helpers:
    # return null without consuming RNG when the filtered list is empty.
    name = runtime.name('gf_卡牌模板内随机非特殊单位类型')
    tokens = list(runtime.program.functions[name][2])
    count = runtime.name('lv_有效类型数量')
    draws = [i for i, token in enumerate(tokens) if token == 'RandomInt']
    if len(draws) != 1 or tokens[draws[0]+1:draws[0]+6] != ['(', '1', ',', count, ')']:
        raise RuntimeError('Template unit draw source changed; review empty-candidate guard')
    start = max(i for i in range(draws[0]) if tokens[i] == 'return')
    tokens[start:start] = ['if', '(', count, '==', '0', ')', '{', 'return', 'null', ';', '}']
    runtime.vm.body_overrides[name] = Parser(tokens, runtime.program.types).statement()
    # Custom cards use template -1. War Mobilization's tier filter must read
    # their own tier instead of indexing the template table with that sentinel.
    name = runtime.name('gt_响应奖励触发器_战争动员_Func')
    tokens = list(runtime.program.functions[name][2])
    template = runtime.name('gv_所有卡牌模板')
    if template in tokens:
        start = tokens.index(template)
        end = tokens.index(runtime.name('lv_star'), start)+1
        expression = tokens[start:end]
        if expression[1:4] != ['[', runtime.name('gv_cards_of_players'), '[']:
            raise RuntimeError('War Mobilization tier filter changed')
        player, slot = expression[4], expression[7]
        def tier(player, slot):
            card = runtime.get('gv_cards_of_players')[player][slot]
            index = card[runtime.name('lv_index')]
            source = runtime.get('gv_所有卡牌模板')[index] if index > 0 else card
            return source[runtime.name('lv_star')]
        runtime.override('sim_WarMobilizationTier', tier)
        tokens[start:end] = ['sim_WarMobilizationTier', '(', player, ',', slot, ')']
        runtime.vm.body_overrides[name] = Parser(tokens, runtime.program.types).statement()
    else:
        # v1.3.5.13 reads the live card tier directly, including custom cards.
        cards = runtime.name('gv_cards_of_players')
        star = runtime.name('lv_star')
        if not any(tokens[i] == cards and star in tokens[i:i+12] and tokens[i:i+12].count('[') == 2
                   for i in range(len(tokens))):
            raise RuntimeError('War Mobilization tier filter changed; review upstream fix')
    name = runtime.name('gf_SearchForCertainCard2')
    tokens = list(runtime.program.functions[name][2])
    start = tokens.index('"WarpInPosition"')
    end = tokens.index('"ValueLowerRandomOne"', start)
    draws = [i for i in range(start, end) if tokens[i] == 'RandomInt']
    if len(draws) != 1:
        raise RuntimeError('Warp target source changed; review empty-target guard')
    draw = draws[0]
    # Original fallback: r = RandomInt(1, StringLength(s)); s = StringSub(...).
    # Match the source shape before wrapping BOTH statements, leaving s empty
    # when no eligible receiver exists. No RNG draw occurs for an empty set.
    if tokens[draw+1:draw+6] != ['(', '1', ',', 'StringLength', '(']:
        raise RuntimeError('Unexpected warp target random expression')
    candidate = tokens[draw+6]
    first_end = tokens.index(';', draw)
    second_end = tokens.index(';', first_end+1)
    if tokens[first_end+1:first_end+4] != [candidate, '=', 'StringSub']:
        raise RuntimeError('Unexpected warp target substring expression')
    begin = draw-2
    guarded = ['if', '(', 'StringLength', '(', candidate, ')', '>', '0', ')', '{']
    guarded += tokens[begin:second_end+1] + ['}']
    tokens[begin:second_end+1] = guarded
    runtime.vm.body_overrides[name] = Parser(tokens, runtime.program.types).statement()
    # ReactorProduction(Marine, <empty>) serializes a missing second unit as
    # an empty substring. The native-null guard alone does not reject Python's
    # empty string. Explicitly reject empty unit grants at the mutation boundary;
    # do not fabricate a zero-cost catalog entry or count a nonexistent unit.
    name = runtime.name('gf_AddUnitsToCard')
    _, params, body = runtime.program.functions[name]
    if len(params) != 6 or params[2][0].name != 'string':
        raise RuntimeError('Unit grant signature changed; review empty-unit guard')
    tokens = list(body)
    tokens[1:1] = ['if', '(', 'StringLength', '(', params[2][1], ')', '==', '0', ')', '{', 'return', '0', ';', '}']
    runtime.vm.body_overrides[name] = Parser(tokens, runtime.program.types).statement()
