"""Source-name lookup and headless policy; original Galaxy text is unmodified."""
import json
import hashlib
import copy
import random
from pathlib import Path

from .galaxy import Program, VM
from .host import Host
from .transaction import setitem


class SourceRuntime:
    def __init__(self, root, seed=0, program=None, catalog=None):
        self.root = Path(root)
        self.seed = seed
        self.program = program or Program(self.root / 'extracted/MapScript.galaxy')
        self.source_hash=hashlib.sha256(self.program.source.encode('utf-8')).hexdigest()
        symbols = json.loads((self.root / 'analysis/symbols.json').read_text(encoding='utf-8'))
        self.names = {v:k for k,v in symbols.items()}
        self.names_reverse = symbols
        self.host = Host(self.root,seed,catalog)
        self.vm = VM(self.program,self.host)
        self.host.vm = self.vm
        from .presentation import install
        install(self)
        from .rule_fixes import install as install_rule_fixes
        install_rule_fixes(self)

    def bootstrap(self, packs=None, heroes=(), cache=False):
        # Only the deterministic no-hero design/registration prefix is shared.
        # Expansion selection, card pools, shop RNG and all turn effects still
        # execute separately. A prefix that consumes RNG is never cached.
        templates=getattr(self.program,'bootstrap_templates',None)
        if templates is None:
            templates=self.program.bootstrap_templates={}
        key=(str(self.root.resolve()),self.host.catalog.fingerprint)
        eligible=cache and not heroes and self.host.rng.getstate()==random.Random(self.seed).getstate()
        template=templates.get(key) if eligible else None
        if template:
            state=copy.deepcopy(template['state'],{id(template['owner']):self.vm})
            self.vm.globals=state.pop('globals');self.vm.coverage=state.pop('coverage')
            self.host.catalog.missing=state.pop('missing')
            self.host.__dict__.update(state)
        else:
            rng=self.host.rng.getstate()
            self._bootstrap_static(heroes)
            if eligible and key not in templates:
                if self.host.rng.getstate()!=rng:
                    templates[key]=False
                else:
                    # The placeholder prevents pristine sparse-array factories
                    # from retaining or reading a live episode's VM. During
                    # restore every factory binds to the receiving VM.
                    owner=object()
                    state=dict(globals=self.vm.globals,coverage=self.vm.coverage,missing=self.host.catalog.missing)
                    state.update({k:getattr(self.host,k) for k in ('data','text_tokens','handles','events',
                                                                 'constants','native_calls','ignored','current_trigger')})
                    templates[key]=dict(owner=owner,state=copy.deepcopy(state,{id(self.vm):owner}))
        self._bootstrap_game(packs)

    def _bootstrap_static(self, heroes):
        self.call('InitGlobals')
        self.call('InitTriggers')
        for group in ('gv__有效玩家','gv_存活玩家组','gv_游玩玩家OB玩家'):
            self.set(group,[1])
        self.get('gv_玩家观看的对象')[1]=1
        for name in ('gf_栈初始化','gf_初始化精英单位类型','gf_初始化原始单位类型',
                     'gf_初始化特殊词条','gf_初始化卡牌升级','gf_突变因子初始化'):
            self.call(name)
        self.call('gf_初始化玩家角色')
        # A solo economy has no teammate/opponent and initially no selected hero.
        self.get('gv_heroCountOfEachPlayer')[1]=0
        self.get('gv_所有已设计的玩家角色')[0][self.name('lv_角色id')]=-1
        for slot in range(1,self.get('gv_______每个玩家角色数量上限')+1):
            self.get('gv_HeroOfPlayer')[1][slot]=0
        if len(heroes)>self.get('gv_______每个玩家角色数量上限'):
            raise ValueError('Too many heroes')
        selected=set()
        for slot,hero in enumerate(heroes,1):
            matches=[i for i in range(1,self.get('gv_已设计角色数量')+1)
                     if hero in (self.get('gv_所有已设计的玩家角色')[i][self.name('lv_角色名称')],
                                 self.get('gv_所有已设计的玩家角色')[i][self.name('lv_名称字符串')])]
            if len(matches)!=1:raise ValueError('Unknown or ambiguous hero: '+str(hero))
            if matches[0] in selected:raise ValueError('Duplicate hero: '+str(hero))
            selected.add(matches[0])
            self.get('gv_HeroOfPlayer')[1][slot]=matches[0]
        self.get('gv_heroCountOfEachPlayer')[1]=len(heroes)
        self.set('gv_单角色标志位',len(heroes)==1)
        self.call('gf_玩家商店参数初始化',1)
        self.set('gv_cardInit',True)
        for i in range(1,self.get('gv_CardPackNumber')+1):
            self.set('gv_LoadingCardPack',i)
            self.host.call('TriggerExecute',self.get('cardPackInitTriggers')[i],True,True)
        self.call('gf_初始化卡牌设计（补充）')
        self._bootstrap_unit_library()

    def _bootstrap_unit_library(self):
        # The encyclopedia initializer also builds economy reward pools.
        # Execute its original collection, morph/elite expansion, supplemental
        # units, hero filter and value ranks. Combat statistics and image paths
        # are outside this environment's single-player economy.
        name = self.name('gf_创建所有卡牌的单位库')
        body = self.program.body(name)
        statements = body[1]
        supplement = self.name('gf_卡牌模板中没有的补充单位')
        boundary = next(i for i, stmt in enumerate(statements)
                        if stmt[0] == 'expr' and stmt[1][0] == 'call' and stmt[1][1] == ('var', supplement))
        prefix = statements[:boundary+1]
        loop_index = next(i for i in range(boundary+1, len(statements)) if statements[i][0] == 'for')
        loop = list(statements[loop_index])
        display = self.name('gv_所有卡牌的单位类型展示单位')
        heroes = self.name('gv_所有卡牌的英雄单位数量')
        retained = [stmt for stmt in loop[-1][1]
                    if (stmt[0] == 'assign' and display in repr(stmt[1]))
                    or (stmt[0] == 'expr' and stmt[1][0] == 'call' and stmt[1][1] == ('var', 'DataTableSetInt') and 'Index' in repr(stmt))
                    or (stmt[0] == 'if' and heroes in repr(stmt))]
        if len(retained) != 3: raise RuntimeError('Unit library source changed; review economy projection')
        loop[-1] = ('block', retained)
        ranking = self.name('gv_快速排序数量')
        suffix = next(i for i in range(loop_index+1, len(statements))
                      if statements[i][0] == 'assign' and statements[i][1] == ('var', ranking))
        projected = ('block', prefix+statements[boundary+1:loop_index]+[tuple(loop)]+statements[suffix:])
        self.vm.body_overrides[name] = projected
        self.call('gf_创建所有卡牌的单位库')

    def _bootstrap_game(self, packs):
        if packs is None: self.call('gf_启用指定拓展包')
        else:
            packs=tuple(packs)
            if not packs or any(type(i) is not int or not 1<=i<=self.get('gv_CardPackNumber') for i in packs):
                raise ValueError('packs must contain valid map pack indices')
            for i in dict.fromkeys(packs): self.call('gf_启用拓展包',i)
        self.call('gf_卡池初始化')
        self.call('gf_初始化卡牌相邻关系',[1])
        self.set('gv_回合数',1)
        self.set('gv_游戏阶段',self.get('ge_游戏阶段_预备阶段'))
        self.call('gf_角色技能在预备阶段')
        self.call('gf_角色第一回合预备阶段判定')
        self.set('gv_游戏阶段',self.get('ge_游戏阶段_商店阶段'))
        self.set('gv_canShopInteract',True)
        self.call('gf_陈列新商品',1)

    def name(self, name): return self.names.get(name,name)
    def get(self,name): return self.vm.globals[self.name(name)]
    def set(self,name,value): setitem(self.vm.globals,self.name(name),value)
    def call(self,name,*args): return self.vm.call(self.name(name),*args)
    def override(self,name,callback): self.vm.overrides[self.name(name)] = callback
