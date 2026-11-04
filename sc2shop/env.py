"""Python reset/step environment using the map's actual shop functions.

Player number and board slots retain Galaxy's 1-based numbering. Rewards are
provided by the caller, never an invented substitute for winning combat.
"""
import copy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .galaxy import Array, Record, GalaxyError
from .catalog import MissingValue
from .host import Trigger
from .source import SourceRuntime
from .transaction import transaction
from .viewmodel import card_view, choice_view
from .rule_fixes import APPLIED_FIXES
from .paths import require_runtime_data


ACTION_RULES = 'source_ui_gated_actions_no_free_swap_v2'


@dataclass(frozen=True)
class Action:
    kind: str
    index: int = 0
    target: int = 0


class InvalidAction(ValueError):
    pass


class ShopEnv:
    """Single-agent economy. ``step`` returns (obs,reward,terminated,truncated,info).

    ``max_rounds`` is a training horizon, not a simulated victory. In particular,
    terminated is always False without an external combat/outcome model.
    Unsupported rules raise and roll back; they never produce fake transitions.
    """
    def __init__(self, root=None, max_rounds=20, max_steps=2000, reward_fn=None, packs=None, heroes=(), cache_catalog=False):
        self.root=require_runtime_data(root)
        if max_rounds<1 or max_steps<1: raise ValueError('Positive horizons required')
        self.max_rounds,self.max_steps,self.reward_fn=max_rounds,max_steps,reward_fn
        self.packs=packs
        self.heroes=tuple(heroes)
        self.cache_catalog=cache_catalog
        self.cache_bootstrap=False
        self.runtime=None
        self.steps=0
        self.truncated=False
        self._snapshot_owner=object()
        self.actions=tuple([Action(k) for k in ('end_turn','refresh','upgrade_tavern','freeze')]
            +[Action(k,i) for k in ('buy','reserve') for i in range(1,9)]
            +[Action(k,i) for k in ('sell','upgrade_card','position') for i in range(1,8)]
            +[Action(k,i) for k in ('play','sell_reserve') for i in range(1,7)]
            +[Action('swap',i,j) for i in range(1,8) for j in range(1,8) if i!=j]
            +[Action('choose',i) for i in range(1,33)]
            +[Action('choice_button')]
            +[Action('hero_skill',i,j) for i in range(1,5) for j in range(-14,8)]
            +[Action('choice_button',2)]) # Append to preserve existing action IDs.

    def reset(self,seed=0,options=None):
        options=options or {}
        unsupported=set(options)-{'packs','heroes'}
        if unsupported: raise ValueError('Unknown reset options: '+str(sorted(unsupported)))
        program=self.runtime.program if self.runtime else None
        catalog=self.runtime.host.catalog if self.runtime and self.cache_catalog else None
        self.runtime=SourceRuntime(self.root,seed,program,catalog)
        self.runtime.bootstrap(options.get('packs',self.packs),options.get('heroes',self.heroes),cache=self.cache_bootstrap)
        self._snapshot_owner=object()
        self.steps=0;self.truncated=False
        self._begin_turn(first=True)
        return self.observe(),self.info()

    def _p(self,name): return self.runtime.get(name)[1]
    def _setp(self,name,value): self.runtime.get(name)[1]=value
    def _field(self,record,name): return record[self.runtime.name(name)]

    def _begin_turn(self,first=False):
        r=self.runtime
        r.set('gv_游戏阶段',r.get('ge_游戏阶段_商店阶段'))
        if first:r.call('gf_角色第一回合进入商店判定')
        r.call('gf_降低升级费用')
        if not first:
            r.call('gf_陈列新商品',1)
            self._setp('gv_陈列商品被锁定',False)
        r.call('gf_每回合开始重置卡牌回合开始效果前')
        r.call('gf_玩家回合开始特效检验',1)
        r.call('gf_清空临时卡牌',1)
        for i in range(1,8):r.call('gf_卡牌回合开始特效检验',1,i)
        r.call('gf_每回合开始重置卡牌回合开始效果后')
        r.call('gf_角色回合开始判定',1)
        r.call('gf_为玩家显示选择对话框',1)

    def _end_turn(self):
        r=self.runtime
        r.set('gv_游戏阶段',r.get('ge_游戏阶段_商店结束阶段'))
        r.call('gf_玩家回合结束特效检验',1)
        for i in range(1,8):r.call('gf_卡牌回合结束特效检验',1,i)
        r.call('gf_角色回合结束判定',1)
        self._after_round_end()
        # The map clears shop-region actors between phases. The next display
        # emits unlock animations for retained slots; old lock markers must go.
        for unit in r.host.handles['units']:
            if unit['type']=='ResourceBlocker' and unit['alive']:r.host.call('UnitRemove',unit)
        if r.get('gv_回合数')>=self.max_rounds:
            self.truncated=True
            return
        # Battle is intentionally external. No enemy, victory or damage fabricated.
        r.call('gf_新的回合晶体矿补充')
        r.call('gf_新的回合瓦斯补充')
        r.call('gf_ChangeFreeFresh',1,-self._p('gv_玩家免费刷新次数之中仅限本回合的部分'),True)
        for i in range(1,8):self._p('gv_cards_of_players')[i]['lv_customValue4']=0
        r.set('gv_回合数',r.get('gv_回合数')+1)
        r.set('gv_游戏阶段',r.get('ge_游戏阶段_预备阶段'))
        r.call('gf_角色技能在预备阶段')
        r.call('gf_预备阶段执行指定回合触发事件')
        self._begin_turn()

    def _choice(self):
        r=self.runtime
        if self._p('gv_选择对话框有效索引列表长度')<1:return None
        idx=self._p('gv_选择对话框有效索引列表')[1]
        return idx,self._p('gv_所有选择对话框')[idx]

    def legal_actions(self):
        if self.runtime is None:raise RuntimeError('Call reset first')
        with transaction(self.runtime.host,rollback=True):
            return self._legal_actions()

    def _purchase_allowed(self,index,mode):
        r=self.runtime
        with transaction(r.host,rollback=True):
            self._setp('gv_玩家已选择的陈列商品',index)
            self._setp('gv_玩家已选择的卡牌',0)
            self._setp('gv_玩家购买状态1购买2暂存3三连',mode)
            r.call('gf_角色购买某张卡牌前',1,index)
            price=r.call('gf_获得玩家卡牌价格',1,index,1 if mode==3 else 0)
            return (mode==3 or not self._p('gv_阻止购买卡牌')) and self._p('gv_玩家的晶体矿数')>=price

    def _refresh_allowed(self):
        if self._p('gv_阻止玩家刷新'):return False
        # The price stored after the previous refresh can be stale (e.g. the
        # Zergling hero's contribution changed). Match the source's preflight,
        # without consuming contributions or changing any other action query.
        with transaction(self.runtime.host,rollback=True):
            self.runtime.call('gf_更新指定玩家主动刷新陈列商品需要晶体矿数',1)
            return (self._p('gv_玩家免费刷新次数')>0 or
                    self._p('gv_玩家的晶体矿数')>=self._p('gv_玩家主动刷新陈列商品需要晶体矿数'))

    def _tavern_upgrade_allowed(self):
        with transaction(self.runtime.host,rollback=True):
            self.runtime.call('gf_角色尝试升级酒馆等级判定',1)
            return (self._p('gv_本次升级酒馆等级可进行') and self._p('gv_玩家的酒馆等级')<6
                    and self._p('gv_玩家的晶体矿数')>=self._p('gv_玩家的升级费用'))

    def _legal_actions(self):
        if self.truncated:return []
        r=self.runtime
        if not r.call('gf_允许商店交互'):return []
        # StartSelectPosition hides the effect-target dialog without clearing
        # its pending flag. The foreground selector must win in both mask and
        # dispatch; ActSelectPosition restores the effect dialog afterwards.
        if self._p('gv_选择场上位置中'):
            return [Action('position',i) for i in range(1,8) if self._p('gv_选择场上位置按钮设定')[i]>0]
        if self._p('gv_应用效果中'):
            origin=self._p('gv_效果发起卡')
            buttons=self._p('gv_应用效果按钮')
            return [Action('position',i) for i in range(1,8)
                    if i!=origin and buttons[i]!=r.host.constants['c_invalidDialogControlId']
                    and self._p('gv_cards_of_players')[i]['lv_index']] + [Action('choice_button')]
        choice=self._choice()
        if choice:
            n=self._field(choice[1],'lv_选项数量')
            if n>32:raise GalaxyError('Choice count exceeds action encoding')
            opts=self._field(choice[1],'lv_所有选项')
            actions=[Action('choose',i) for i in range(1,n+1) if self._field(opts[i],'lv_接受鼠标')]
            if self._field(choice[1],'lv_下方触发器') is not None:actions.append(Action('choice_button'))
            if self._field(choice[1],'lv_下方触发器2') is not None:actions.append(Action('choice_button',2))
            return actions
        actions=[Action('end_turn'),Action('freeze')]
        if self._refresh_allowed():
            actions.append(Action('refresh'))
        if self._tavern_upgrade_allowed():
            actions.append(Action('upgrade_tavern'))
        cards=self._p('gv_cards_of_players')
        board=[i for i in range(1,8) if cards[i]['lv_index']]
        shop=self._p('gv_card_templates_of_players_in_shop')
        reserve_count=sum(bool(shop[i]) for i in range(9,15))
        for i in range(1,9):
            template=shop[i]
            if not template:continue
            card=r.get('gv_所有卡牌模板')[template]
            auxiliary=card['lv_Identify']==r.get('ge_卡牌识别符_辅助卡')
            support=card['lv_Identify']==r.get('ge_卡牌识别符_支援牌')
            triple=r.call('gf_卡牌模板能否够凑成三连',1,template)
            # The original card dialog hides buy/play for support cards
            # (MapScript:66725); the internal purchase function does not.
            if not support and (len(board)<7 or auxiliary and board or triple) and self._purchase_allowed(i,3 if triple else 1):actions.append(Action('buy',i))
            if reserve_count<6 and self._purchase_allowed(i,2):actions.append(Action('reserve',i))
        for i in board:
            # Sale protection is enforced by the UI listener, not the internal
            # sell function (MapScript:47969).
            if not cards[i]['lv_evolved2']:actions.append(Action('sell',i))
            if self._p('gv_玩家的瓦斯数')>=self._p('gv_玩家升级需要的瓦斯数') and cards[i]['lv_effects']<self._p('gv_卡牌的升级数量的当前上限'):
                actions.append(Action('upgrade_card',i))
            # Repositioning is entered by specific hero skills/card effects,
            # then handled by the source's position-selection callback. There
            # is no unconditional swap action in the map's ordinary shop UI.
        for i in range(1,7):
            template=shop[i+8]
            if template:
                actions.append(Action('sell_reserve',i))
                identify=r.get('gv_所有卡牌模板')[template]['lv_Identify']
                if identify!=r.get('ge_卡牌识别符_支援牌') and (len(board)<7 or r.call('gf_卡牌模板能否够凑成三连',1,template) or identify==r.get('ge_卡牌识别符_辅助卡') and board):
                    actions.append(Action('play',i))
        # A skill action is a button attempt; original source enforces its costs,
        # cooldown and contextual restrictions, and may legitimately do nothing.
        if not r.get('gv_暂时禁用角色技能按钮'):
            for slot in range(1,self._p('gv_heroCountOfEachPlayer')+1):
                for target in [0]+board+[-i for i in range(1,15) if shop[i]]:
                    actions.append(Action('hero_skill',slot,target))
        return actions

    def _after_round_end(self):
        """Extension hook: after shop end effects, before next-round effects."""

    def action_mask(self):
        legal=set(self.legal_actions())
        return [a in legal for a in self.actions]

    def step(self,action):
        if isinstance(action,int):
            if not 0<=action<len(self.actions):raise InvalidAction('Action ID out of range')
            action=self.actions[action]
        elif isinstance(action,dict):action=Action(**action)
        if action not in self.legal_actions():raise InvalidAction('Illegal action: '+repr(action))
        return self._step(action)

    def _step(self,action):
        """Apply an already validated Action; public callers use step()."""
        before=self.observe() if self.reward_fn else None
        old_steps,old_truncated=self.steps,self.truncated
        try:
            with transaction(self.runtime.host):
                self._apply(action)
                self.steps+=1
                if self.steps>=self.max_steps:self.truncated=True
                obs=self.observe()
                reward=float(self.reward_fn(before,action,obs)) if self.reward_fn else 0.0
                return obs,reward,False,self.truncated,self.info()
        except Exception as exc:
            self.steps,self.truncated=old_steps,old_truncated
            exc.source_stack=[self.runtime.names_reverse.get(n,n) for n in getattr(exc,'galaxy_stack',[])]
            raise

    def _apply(self,a):
        r=self.runtime
        if a.kind=='end_turn':self._end_turn()
        elif a.kind=='refresh':r.call('gf_尝试主动刷新商品',1)
        elif a.kind=='upgrade_tavern':r.call('gf_尝试升级酒馆等级',1)
        elif a.kind=='freeze':
            self._setp('gv_陈列商品被锁定',not self._p('gv_陈列商品被锁定'))
            r.call('gf_锁定解锁效果',1)
        elif a.kind in ('buy','reserve'):
            self._setp('gv_玩家已选择的陈列商品',a.index)
            self._setp('gv_玩家已选择的卡牌',0)
            fn='gf_尝试暂存商品' if a.kind=='reserve' else ('gf_尝试三连商品' if r.call('gf_选择的商品能否够凑成三连',1) else 'gf_尝试购买商品')
            r.call(fn,1)
        elif a.kind in ('play','sell_reserve'):
            self._setp('gv_玩家已选择的陈列商品',a.index+8)
            self._setp('gv_玩家已选择的卡牌',0)
            fn='gf_尝试出售暂存卡牌'
            if a.kind=='play':fn='gf_TryTrippleKeptCard' if r.call('gf_选择的商品能否够凑成三连',1) else 'gf_暂存商品尝试进场'
            r.call(fn,1)
        elif a.kind in ('sell','upgrade_card'):
            self._setp('gv_玩家已选择的卡牌',a.index)
            self._setp('gv_玩家已选择的陈列商品',0)
            r.call('gf_尝试出售场上卡牌' if a.kind=='sell' else 'gf_尝试升级卡牌',1)
        elif a.kind=='swap':
            raise InvalidAction('Direct swap is not a source-authorized shop action')
        elif a.kind=='choose':
            idx,_=self._choice()
            self._setp('gv_当前有效的选择对话框索引',idx)
            r.call('gf_选择对话框执行选择',1,idx,a.index)
        elif a.kind=='position':
            if self._p('gv_选择场上位置中'):
                r.call('gf_ActSelectPosition',1,a.index)
            elif self._p('gv_应用效果中'):
                r.call('gf_应用效果对话框按钮监听事件',1,self._p('gv_应用效果按钮')[a.index])
        elif a.kind=='choice_button':
            if self._p('gv_应用效果中'):
                r.call('gf_应用效果取消',1)
                return
            idx,dialog=self._choice()
            self._setp('gv_当前有效的选择对话框索引',idx)
            if a.index==2:
                # Exact second-button dispatch from the source listener at
                # readable Galaxy 50373; no rendered control IDs in headless mode.
                r.set('gv_选择对话框触发玩家',1)
                r.set('gv_选择对话框触发关联值',self._field(dialog,'lv_关联值'))
                r.set('gv_选择对话框触发关联值2',self._field(dialog,'lv_关联值2'))
                r.host.call('TriggerExecute',self._field(dialog,'lv_下方触发器2'),True,True)
                if self._field(dialog,'lv_点击下方按钮关闭对话框2'):
                    r.call('gf_销毁当前显示的选择对话框并尝试推入新选择对话框',1)
            else:r.call('gf_选择对话框执行下方按钮',1,idx)
        elif a.kind=='hero_skill':
            self._setp('gv_玩家已选择的卡牌',max(0,a.target))
            self._setp('gv_玩家已选择的陈列商品',max(0,-a.target))
            r.call('gf_尝试使用角色技能',1,a.index)
        else:raise InvalidAction('Unknown action '+a.kind)

    def _card(self,card,zone='board'):
        if not card['lv_index']:return None
        units=Counter(card['lv_unitType'][i] for i in range(1,card['lv_units']+1))
        return {'template_id':card['lv_index'],'name':card['lv_name'],'tier':card['lv_star'],
                'race':card['lv_race'],'golden':card['lv_evolved'],'units':dict(units),
                'state':self._plain(card), **card_view(self,card,zone)}

    def _plain(self,x):
        if isinstance(x,Record):return {self.runtime.names_reverse.get(k,k):self._plain(v) for k,v in x.fields.items()}
        if isinstance(x,Array):return {str(k):self._plain(v) for k,v in x.data.items()}
        if isinstance(x,MissingValue):return {'unresolved':x.reason}
        if isinstance(x,Trigger):return {'trigger':self.runtime.names_reverse.get(x.name,x.name),'enabled':x.enabled}
        if isinstance(x,dict):return {str(k):self._plain(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [self._plain(v) for v in x]
        return x

    def observe(self):
        if self.runtime is None:raise RuntimeError('Call reset first')
        with transaction(self.runtime.host,rollback=True):
            return self._observe()

    def _observe(self):
        r=self.runtime;shop=self._p('gv_card_templates_of_players_in_shop')
        templates=r.get('gv_所有卡牌模板')
        choice=self._choice()
        return {'round':r.get('gv_回合数'),'tier':self._p('gv_玩家的酒馆等级'),
                'minerals':self._p('gv_玩家的晶体矿数'),'mineral_cap':self._p('gv_玩家的晶体矿上限'),
                'gas':self._p('gv_玩家的瓦斯数'),'upgrade_cost':self._p('gv_玩家的升级费用'),
                'free_refreshes':self._p('gv_玩家免费刷新次数'),'frozen':self._p('gv_陈列商品被锁定'),
                'shop':[self._card(templates[shop[i]],'shop') if shop[i] else None for i in range(1,9)],
                'reserve':[self._card(templates[shop[i]],'reserve') if shop[i] else None for i in range(9,15)],
                'board':[self._card(self._p('gv_cards_of_players')[i]) for i in range(1,8)],
                'pending_choice':self._plain(choice[1]) if choice else None,
                'choice_view':choice_view(self,choice[1]) if choice else None,
                'position_pending':self._p('gv_选择场上位置中') or self._p('gv_应用效果中'),
                'effect_target_pending':self._p('gv_应用效果中'),
                'heroes':[self._plain(r.get('gv_所有已设计的玩家角色')[self._p('gv_HeroOfPlayer')[i]]) for i in range(1,self._p('gv_heroCountOfEachPlayer')+1)],
                'action_mask':self.action_mask()}

    def info(self):
        r=self.runtime
        return {'steps':self.steps,'combat_simulated':False,'other_players_simulated':False,
                'map_script_sha256':r.source_hash,
                'rule_fixes':list(APPLIED_FIXES),
                'reward_provided':self.reward_fn is not None,'source_functions_executed':len(r.vm.coverage),
                'missing_catalog_fields':sorted(r.host.catalog.missing),
                'fidelity':'experimental_source_runtime_not_engine_validated'}

    def get_state(self):
        """Opaque in-memory snapshot, restorable within this episode only."""
        if self.runtime is None:raise RuntimeError('Call reset first')
        r=self.runtime
        state=copy.deepcopy({'globals':r.vm.globals,'data':r.host.data,
                'rng':r.host.rng.getstate(),'steps':self.steps,'truncated':self.truncated,
                'text_tokens':r.host.text_tokens,'handles':r.host.handles,'events':r.host.events})
        state['_owner']=self._snapshot_owner
        return state

    def set_state(self,state):
        r=self.runtime
        if state.get('_owner') is not self._snapshot_owner:raise ValueError('Snapshot belongs to another environment or reset')
        state=copy.deepcopy({k:v for k,v in state.items() if k!='_owner'})
        r.vm.globals=state['globals'];r.host.data=state['data']
        r.host.rng.setstate(state['rng']);r.host.text_tokens=state['text_tokens']
        r.host.handles=state['handles'];r.host.events=state['events']
        self.steps=state['steps'];self.truncated=state['truncated']
