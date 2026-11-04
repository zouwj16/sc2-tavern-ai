"""Current selectable implementations, not obsolete same-name hero callbacks.

IDs 50..63 append to the existing cohort. Typed inventories live in GameState;
FEATURES contains counters only.
"""
import copy
import math
from contextlib import contextmanager
from dataclasses import replace

from .state import Card, CardRules, ChoiceOption, Unit
from .events import Event, EventKind, grant_units
from .mechanics import live_slots, remove_card, take_cards
from .heroes_fourth import menu

NAMES = ('幽灵', '科学球', '泰凯斯', '雷神', '火蝠', '医疗运输机',
         '王虫', '易爆感染体', '爆虫', '破坏者', '亚顿之矛', '阿拉纳克', '泽拉图', '混合体')
MAP_IDS = (18, 26, 53, 34, 66, 89, 14, 57, 87, 90, 71, 63, 80, 44)
FEATURES = ('ghost_emp', 'ghost_changed_round', 'science_uses', 'science_count',
            'firebat_uses', 'infested_cooldown', 'ravager_charges',
            'overlord_entry_spent', 'overlord_sale_spent', 'medivac_count',
            'adun_fragments', 'adun_cursor', 'zeratul_race', 'zeratul_streak',
            'zeratul_required', 'zeratul_done0', 'zeratul_done1', 'zeratul_done2', 'zeratul_done3')
PURPOSES = ('hero_thor', 'hero_explode_zone', 'hero_explode_shop', 'hero_explode_reserve',
            'hero_medivac_load', 'hero_medivac_buy', 'hero_adun')
STAGES = {'雷神': 17, '破坏者': 18, '阿拉纳克': 19, '易爆感染体': 20}
HYBRIDS = ('HybridReaver', 'HybridNemesis', 'HybridDestroyer',
           'HybridBehemoth2', 'HybridDominatorVoid', 'HybridGeneral')


def battle_upgrades(state):
    h=state.hero_state
    if state.hero=='幽灵': return (3,) if h['ghost_emp'] else ()
    if state.hero=='泽拉图':
        return tuple(u for r,u in enumerate((11,20,18,30)) if h['zeratul_done'+str(r)])
    return ()


@contextmanager
def combat_scope(env):
    """Transient combat buffs never occupy permanent upgrade slots."""
    upgrades=battle_upgrades(env.state)
    if not upgrades:
        yield
        return
    board=env.state.board
    env.state.board=[replace(c,upgrades=c.upgrades+list(upgrades)) if c else None for c in board]
    try: yield
    finally: env.state.board=board


def initialize(env):
    name, h = env.state.hero, env.state.hero_state
    if name == '科学球': h['science_uses'] = 2
    elif name == '破坏者': h['ravager_charges'] = 1
    elif name == '泽拉图': h['zeratul_required'] = 3
    elif name == '亚顿之矛':
        # The map designs 35 card rewards and 15 upgrades, then shuffles a
        # per-player permutation. Each successful exchange advances one slot.
        for _ in range(35):
            card = env.pool.draw(env.rng, -env.rng.randint(2, 6))
            env.pool.return_card(card)
            if not card: raise ValueError('Adun requires a nonempty level 2..6 pool')
            env.state.hero_catalog.append((1, card, env.rules.templates[card].tier * 3))
        env.state.hero_catalog += [(3, env.rng.randint(4, 40), 30) for _ in range(15)]
        # Match the original full-range-swap shuffle, rather than replacing it
        # with a different shuffle algorithm.
        for i in range(50):
            j = env.rng.randrange(50)
            env.state.hero_catalog[i], env.state.hero_catalog[j] = env.state.hero_catalog[j], env.state.hero_catalog[i]
        env.state.hero_offers = [0, 1, 2, 3, 4]
        h['adun_cursor'] = 5
    elif name == '泰凯斯':
        env.change_minerals(-3)
        slot = next(i for i in range(1, 8) if not env.state.board[i])
        env._enter_card(151, slot)
        card = env.state.board[slot]
        card.behavior, card.rules = 'outlaw', ()
        card.custom5 = 1
        card.custom = [0] * 21


def prepare(env):
    h = env.state.hero_state
    if env.state.hero == '易爆感染体':
        # Map checks zero BEFORE the common preparation decrement. A shop
        # destruction at r is available again at r+2 in AI+13.
        h['used'] = int(h['infested_cooldown'] > 0)
        h['infested_cooldown'] = max(0, h['infested_cooldown'] - 1)
    elif env.state.hero == '破坏者': h['used'] = 0


def round_start(env):
    name, h = env.state.hero, env.state.hero_state
    if name in ('科学球', '医疗运输机', '王虫'): h['used'] = 0
    if name == '王虫': h['overlord_entry_spent'] = h['overlord_sale_spent'] = 1
    elif name == '泽拉图': h['zeratul_streak'] = 0
    elif name == '医疗运输机' and env.state.hero_stock:
        unique = list(dict.fromkeys(env.state.hero_stock))
        for i in range(len(unique)):
            j = env.rng.randrange(len(unique)); unique[i], unique[j] = unique[j], unique[i]
        shown = unique[:5]
        choice = menu(env, 'hero_medivac_buy', [ChoiceOption(1, t, affected=1) for t in shown])
        choice.footer = 'hero_medivac_decline'
        # Clear is a terminal sixth option, not a second action ID / reopen.
        choice.options += (ChoiceOption(0, 0, title='清空本轮陈列的装载卡牌'),)
        env.change_minerals(-2)


def round_end(env):
    if env.state.hero == '阿拉纳克':
        for s in live_slots(env):
            c = env.state.board[s]
            if c.template_id != -1: grant_units(env, s, 'Supplicant', 2 if c.tier == 6 else 1)
    elif env.state.hero == '混合体':
        for tier in range(1, 7):
            slots = [s for s in live_slots(env) if env.state.board[s].tier == tier and env.state.board[s].race != 3]
            races = [sum(env.state.board[s].race == r for s in slots) for r in range(3)]
            count = min(len(slots)//2, len(slots)-max(races))
            for s in slots[:count]: grant_units(env, s, HYBRIDS[tier-1], 1)


def entered(env, slot):
    name, h, c = env.state.hero, env.state.hero_state, env.state.board[slot]
    if name == '科学球' and h['science_uses'] and len(env.state.hero_units) < 200:
        real = [u.type for u in c.units if env.rules.unit_filters.nonspecial[u.type]]
        # The map appends an empty unit when no eligible unit exists. Retain
        # that record's capacity and ordering without creating a fake unit.
        highest = max(real, key=env.rules.economic_unit_values.__getitem__, default='')
        env.state.hero_units.append(highest)
        h['science_count'] = len(env.state.hero_units)
    elif name == '王虫' and not h['overlord_entry_spent']:
        kinds = [u.type for u in c.units if env.rules.unit_filters.nonspecial[u.type]]
        _copy_random(env, slot, kinds, math.ceil(len(kinds)*.2))
        h['overlord_entry_spent'] = 1
    elif name == '泽拉图':
        race = c.race
        eligible = c.tier >= 3 and not h['zeratul_done'+str(race)]
        h['zeratul_streak'] = h['zeratul_streak']+1 if eligible and race == h['zeratul_race'] else int(eligible)
        h['zeratul_race'] = race
        if h['zeratul_streak'] >= h['zeratul_required'] and eligible:
            h['zeratul_done'+str(race)] = 1
            h['zeratul_streak'] = 0
            h['zeratul_required'] += 2
            tier = env.state.player['gv_玩家的酒馆等级']
            env.pool.prepare_discover(env.rng, race=race, minimum=tier, maximum=tier)
            options = [ChoiceOption(1, t, affected=1) for i in range(1,4) if (t:=env.pool.take_discover(i))]
            if options:
                choice=menu(env,'',options)
                choice.return_unselected=True


def _copy_random(env, slot, candidates, count):
    # Explicitly bounded even for empty/special-only cards, unlike the map's
    # old while(count>0) helper which never advances for an empty candidate set.
    if not candidates: return
    count = min(count, 200-len(env.state.board[slot].units))
    for start in range(0, count, len(candidates)):
        order = list(candidates)
        for i in range(len(order)):
            j=env.rng.randrange(len(order));order[i],order[j]=order[j],order[i]
        for kind in order[:count-start]: grant_units(env, slot, kind, 1)


def sold_post(env, card):
    h = env.state.hero_state
    if env.state.hero == '王虫' and not h['overlord_sale_spent']:
        for u in card.units:
            for _ in range(2):
                if len(env.state.temporary_units) < 2000: env.state.temporary_units.append(copy.deepcopy(u))
        h['overlord_sale_spent'] = 1
        env.state.player['gv_玩家利用的临时卡牌数量']=max(0,(len(env.state.temporary_units)-1)//200)
    sold_template(env, card.template_id, tier=card.tier)


def sold_template(env, template, *, tier=None):
    if env.state.hero == '亚顿之矛':
        env.state.hero_state['adun_fragments'] += env.rules.templates[template].tier if tier is None else tier


def upgraded(env):
    h = env.state.hero_state
    if env.state.hero == '雷神': h['used'] = 0
    elif env.state.hero == '破坏者': h['ravager_charges'] += 1


def purchased(env):
    if env.state.hero == '医疗运输机': env.state.hero_state['used'] = 0


def thor_options(env, c):
    current=(env.rules.templates[c.rules[0].template].data['lv_specialString']
             if c.behavior=='template' and len(c.rules)==1 and not c.rules[0].variant else None)
    return [i for i,t in env.rules.templates.items() if t.tier == c.tier and t.race == c.race
            and t.pack == 1 and t.identity not in (2,4) and i != 128
            and t.data['lv_specialString'] != current]


def targets(env):
    name = env.state.hero
    result=[]
    for s in live_slots(env):
        c=env.state.board[s]
        if name == '雷神' and 1 <= c.tier <= 5 and thor_options(env,c): result.append(s)
        elif name in ('破坏者','易爆感染体'): result.append(s)
        elif name == '阿拉纳克' and any(i!=s and sum(u.type=='Supplicant' for u in env.state.board[i].units)>=4 for i in live_slots(env)): result.append(s)
    return result


def _adun_usable(env, index):
    kind, value, cost = env.state.hero_catalog[env.state.hero_offers[index]]
    if cost > env.state.hero_state['adun_fragments']: return False
    if kind == 1: return True
    from .upgrades import eligible
    return any(len(c.upgrades)<env.state.player['gv_卡牌的升级数量的当前上限'] and eligible(env,c,value) for c in env.state.board if c)


def available(env):
    name,h=env.state.hero,env.state.hero_state
    if name=='幽灵': return h['ghost_changed_round']!=env.state.round
    if name=='亚顿之矛': return any(_adun_usable(env,i) for i in range(5)) or env.state.player['gv_玩家的瓦斯数']>=1
    if name=='阿拉纳克': return bool(targets(env))
    if name=='火蝠': return h['firebat_uses']<6 and any(env.state.board)
    if name in ('爆虫','泰凯斯','泽拉图','混合体') or h['used']: return False
    if name=='王虫': return True
    if name=='科学球': return h['science_uses']>0 and any(not env.state.board[s] or env.state.board[s].template_id == -10 for s in range(1,8))
    if name=='破坏者': return h['ravager_charges']>0 and bool(targets(env))
    if name=='医疗运输机': return len(env.state.hero_stock)<500 and any(env.state.shop[s] for s in range(1,8))
    if name=='易爆感染体': return bool(targets(env)) or any(env.state.shop[1:])
    if name=='雷神': return bool(targets(env))
    return False


def _adun_menu(env):
    options=[]
    for i in range(5):
        kind,value,cost=env.state.hero_catalog[env.state.hero_offers[i]]
        options.append(ChoiceOption(2 if kind==1 else 3,value,affected=i,accepts_mouse=_adun_usable(env,i)))
    if env.state.player['gv_玩家的瓦斯数']>=1: options.append(ChoiceOption(0,0,title='消耗1瓦斯刷新'))
    if not any(o.accepts_mouse for o in options):
        # First original option is a free terminal exit, never a reopen.
        from dataclasses import replace
        options[0]=replace(options[0],accepts_mouse=True,boolean=True)
    menu(env,'hero_adun',options)


def activate(env):
    name,h=env.state.hero,env.state.hero_state
    if name=='幽灵': h['ghost_emp']=1-h['ghost_emp'];h['ghost_changed_round']=env.state.round
    elif name=='王虫': h['used']=1;h['overlord_entry_spent']=h['overlord_sale_spent']=0
    elif name=='科学球':
        slot=next((s for s in range(1,8) if env.state.board[s] and env.state.board[s].template_id == -10), None)
        if slot is None:
            slot=next(s for s in range(1,8) if not env.state.board[s])
            card=Card(-10,'观察样本',1,3,5,0,[],[],'',location=slot,gold=True)
            env.state.next_board_id+=1;card.instance_id=env.state.next_board_id
            env.state.board[slot]=card
        for u in env.state.hero_units: grant_units(env,slot,u,1)
        h['science_uses']-=1;h['used']=1
    elif name=='火蝠':
        value=sum(card_value(env,s) for s in live_slots(env))
        for s in list(live_slots(env)): remove_card(env,s)
        for _ in range(int(value)//2000):
            env.pool.prepare_discover(env.rng,minimum=5,maximum=5)
            options=[ChoiceOption(1,t,affected=1) for i in range(1,4) if (t:=env.pool.take_discover(i))]
            if options:
                choice=menu(env,'',options)
                choice.return_unselected=True
        h['firebat_uses']+=1
    elif name=='医疗运输机':
        menu(env,'hero_medivac_load',[ChoiceOption(2,env.state.shop[s],affected=s) for s in range(1,8) if env.state.shop[s]])
    elif name=='亚顿之矛': _adun_menu(env)
    elif name=='易爆感染体':
        options=[]
        if targets(env): options.append(ChoiceOption(0,1,title='场上'))
        if any(env.state.shop[1:9]): options.append(ChoiceOption(0,2,title='商店'))
        if any(env.state.shop[9:]): options.append(ChoiceOption(0,3,title='暂存区'))
        menu(env,'hero_explode_zone',options)
    else: h['stage']=STAGES[name]


def select(env, slot):
    name,h,c=env.state.hero,env.state.hero_state,env.state.board[slot]
    h['stage']=h['source']=0
    if name=='雷神': _thor_menu(env,slot,0)
    elif name=='破坏者':
        h['ravager_charges']-=1;h['used']=1
        for kind in (EventKind.SELF_ENTER,EventKind.ROUND_START,EventKind.ROUND_END):
            env.events.emit(Event(kind,slot),slots=(slot,))
    elif name=='阿拉纳克':
        sources=[s for s in live_slots(env) if s!=slot and sum(u.type=='Supplicant' for u in env.state.board[s].units)>=4]
        from .production import remove_unit
        for s in list(live_slots(env)): remove_unit(env,s,'Supplicant',-1)
        take_cards(env,slot,sources)
    elif name=='易爆感染体':
        _explode(env,c.tier,card_value(env,slot))
        remove_card(env,slot)


def _thor_menu(env,slot,start):
    values=thor_options(env,env.state.board[slot])
    more=len(values)-start>10;end=start+9 if more else len(values)
    options=[ChoiceOption(2,t) for t in values[start:end]]
    if more: options.append(ChoiceOption(0,end,title='下一页'))
    menu(env,'hero_thor',options,linked=slot)


def _explode(env,tier,value):
    env.change_minerals(max(1,min(int(value)//500,tier*2)))
    env.state.hero_state['used']=1


def card_value(env,slot):
    return sum(int(env.rules.economic_unit_values[u.type]) for u in env.state.board[slot].units if not u.phantom)+int(env.state.positions['gv_献祭卡牌额外资源'][slot])


def choose(env,choice,option):
    name=choice.purpose;h=env.state.hero_state
    if name=='hero_thor':
        if option.kind==0: _thor_menu(env,choice.linked,option.value);return
        c=env.state.board[choice.linked];t=env.rules.templates[option.value]
        c.effect_text=t.data['lv_specialString'];c.rules=(CardRules(option.value),)
        c.behavior='template';c.custom=[0]*21
        if c.template_id==20: c.identity=5
        h['used']=1
        env.events.emit(Event(EventKind.SELF_ENTER,choice.linked),slots=(choice.linked,))
    elif name=='hero_explode_zone':
        if option.value==1: h['stage']=STAGES['易爆感染体']
        else:
            slots=range(1,9) if option.value==2 else range(9,15)
            menu(env,'hero_explode_shop' if option.value==2 else 'hero_explode_reserve',
                 [ChoiceOption(2,env.state.shop[s],affected=s) for s in slots if env.state.shop[s]])
    elif name in ('hero_explode_shop','hero_explode_reserve'):
        c=Card.from_template(env.rules.templates[option.value])
        value=sum(env.rules.economic_unit_values[u.type] for u in c.units)
        _explode(env,c.tier,value)
        if name=='hero_explode_shop': h['infested_cooldown']+=1
        env._clear_good(option.affected,return_to_pool=True)
    elif name=='hero_medivac_load':
        env.state.hero_stock.append(option.value);h['medivac_count']=len(env.state.hero_stock)
        env._clear_good(option.affected,return_to_pool=True);h['used']=1
    elif name=='hero_medivac_buy':
        if option.kind==0:
            shown={o.value for o in choice.options if o.kind==1}
            env.state.hero_stock=[t for t in env.state.hero_stock if t not in shown]
            env.change_minerals(2)
        else: env.state.hero_stock.remove(option.value)
        h['medivac_count']=len(env.state.hero_stock)
    elif name=='hero_adun':
        if option.boolean: return
        if option.kind==0:
            env.change_gas(-1)
            for i in range(5): _adun_refresh(env,i)
            _adun_menu(env)
        else:
            kind,value,cost=env.state.hero_catalog[env.state.hero_offers[option.affected]]
            h['adun_fragments']-=cost
            if kind==1: env._receive_card(value)
            else:
                from .upgrades import add
                for s in list(live_slots(env)): add(env,s,value)
            _adun_refresh(env,option.affected)


def _adun_refresh(env,slot):
    h=env.state.hero_state
    env.state.hero_offers[slot]=h['adun_cursor']%50
    h['adun_cursor']=(h['adun_cursor']+1)%50


def decline(env,choice):
    if choice.footer=='hero_medivac_decline': env.change_minerals(2)


def outlaw_event(env,slot,event):
    """The evolving outlaw card, including the repeatable final mission."""
    if event.kind not in (EventKind.ENTER_PRE,EventKind.REFRESH_PRE,EventKind.MISSION_SELF): return
    c=env.state.board[slot]
    if not c:return
    stage=min(c.custom5,7)
    if stage<1: return
    threshold=(4,2,4,6,4,6,4)[stage-1]
    index=stage-1
    if event.kind is EventKind.MISSION_SELF:
        if c.custom[index]<threshold: return
    elif event.kind in (EventKind.ENTER_PRE,EventKind.REFRESH_PRE):
        entry=event.kind is EventKind.ENTER_PRE
        refresh=event.kind is EventKind.REFRESH_PRE
        if refresh and stage in (1,3,4) or entry and stage in (2,5,6,7):
            from .terran import mission
            mission(env,slot,index,threshold)
        return
    else: return
    c.custom[index]=0
    c.custom5=min(7,stage+1);c.tier=min(7,stage+1)
    if stage==1:
        env.state.player['gv_玩家的升级费用']=max(0,env.state.player['gv_玩家的升级费用']-4)
        grant_units(env,slot,'Reactor',1)
    elif stage==2: grant_units(env,slot,'Marine',4)
    elif stage in (3,4):
        if stage==3:
            from .upgrades import add
            add(env,slot,10)
        env._receive_card(env.pool.draw(env.rng,-env.state.player['gv_玩家的酒馆等级']))
    elif stage==5: env.change_minerals(4);grant_units(env,slot,'SiegeTank',2)
    elif stage==6: grant_units(env,slot,'Odin',1)
    else: grant_units(env,slot,'ThorAP2',1)
