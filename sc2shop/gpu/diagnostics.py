"""Explicit device-to-native inspection for offline tests, never training."""
import ctypes as C
from pathlib import Path
import subprocess
from sc2shop.rounds import TRAINING_ROUNDS
import numpy as np
from .role_ids import ARTANIS_GUARD_ROLE_ID

FIELDS={
 'World': 'round steps done phase hero pack_mask next_shop_id next_board_id shop shop_ids remaining player positions hero_state hero_units hero_stock hero_catalog hero_offers board retired operations previous_operations round_scores potential turn_steps forced_turns choices choice_order choice_count last_choice_id target selection temporary_units temporary_count upgrade_counts hero_purchased start_count end_count highest_hatched target_queue target_count start_rewards end_rewards mobilized_units mobilized_count narud_destroyed'.split(),
 'Card': 'present template_id display_template tier race identity subtype instance_id location flags behavior unit_count upgrade_count custom artanis_guard dark_container war_pig_warps units upgrades role_count roles'.split(),
 'Choice': 'id round linked linked2 selected count return_unselected footer purpose role_index role_template options'.split(),
}
PURPOSES=('', 'remove_upgrade','remove_upgrade_gold','greedy','card_variant','scorched_earth',
 'hero_discover','hero_reserve3','hero_reserve5','hero_cyclone','hero_raynor','hero_viking','hero_evolution',
 'hero_starport','hero_overseer','hero_hanson','hero_jukebox_tier','hero_jukebox_race','hero_jukebox_card','hero_oracle',
 'hero_thor','hero_explode_zone','hero_explode_shop','hero_explode_reserve','hero_medivac_load','hero_medivac_buy','hero_adun')


class Inspector:
    def __init__(self, env, build):
        self.env=env
        source=Path(__file__).parent
        keys=[(kind,field) for kind,fields in FIELDS.items() for field in ['size',*fields]]
        body=['#include "state.cuh"','#include <stddef.h>','using namespace tavern;','extern "C" void offsets(uint64_t* out){']
        for i,(kind,field) in enumerate(keys):
            body.append(f'out[{i}]='+ (f'sizeof({kind})' if field=='size' else f'offsetof({kind},{field})')+';')
        body.append('}')
        build=Path(build);path=build/'inspect_layout.cu';path.write_text('\n'.join(body))
        lib=build/'inspect_layout.so'
        from .runtime import NVCC, cuda_arch
        subprocess.run([NVCC,'-O0','-std=c++17','-arch='+cuda_arch(),'-shared','-Xcompiler','-fPIC',
                        '-I',str(source),'-I',str(build),str(path),'-o',str(lib)],check=True)
        native=C.CDLL(str(lib));native.offsets.argtypes=[C.c_void_p]
        offsets=np.zeros(len(keys),np.uint64);native.offsets(offsets.ctypes.data)
        self.layout={kind:{} for kind in FIELDS}
        for (kind,field),value in zip(keys,offsets):self.layout[kind][field]=int(value)
        self.units={id:name for name,id in env.metadata.units.items()}
        self.descriptors=env.tables['policy_descriptors'].cpu().numpy()

    def load(self, row, native):
        from sc2shop.native.state import Card,Unit,CardRules,CardChoice,ChoiceOption,TargetKind,TargetRequest,PositionSelection,PendingReward
        from sc2shop.native.heroes import NAMES
        L=self.layout;W=L['World'];D=L['Card'];Q=L['Choice']
        def array(offset,n,dtype=np.int32):return np.frombuffer(row,dtype,count=n,offset=offset)
        def scalar(offset):return int(array(offset,1)[0])
        def w(name):return scalar(W[name])
        def card(offset):
            if not scalar(offset+D['present']):return None
            v={name:scalar(offset+D[name]) for name in ('template_id','tier','race','identity','subtype','instance_id','location','flags','behavior','unit_count','upgrade_count','role_count','artanis_guard','dark_container','war_pig_warps')}
            name = ('' if v['template_id'] == 0 else '观察样本' if v['template_id']==-10 else '机械工厂' if v['template_id'] == -2 else native.rules.generated['egg']['name']
                    if v['template_id'] == -1 else ('被感染的' if v['behavior'] == 5 else '') + native.rules.templates[scalar(offset+D['display_template'])].name)
            if v['behavior'] == 4:name = native.rules.generated['queen']['name']
            c=Card(v['template_id'],name,v['tier'],v['race'],v['identity'],v['subtype'],
                [Unit(self.units[int(u)]) for u in array(offset+D['units'],v['unit_count'],np.uint16)],
                array(offset+D['upgrades'],v['upgrade_count']).tolist(),'')
            c.instance_id=v['instance_id'];c.location=v['location']
            c.gold=bool(v['flags']&1);c.sale_protected=bool(v['flags']&2);c.evolved3=bool(v['flags']&4);c.unit_type3=bool(v['flags']&8);c.units2=bool(v['flags']&16)
            c.behavior=('template','miner','egg','inert','queen','infected','factory','outlaw')[v['behavior']]
            c.artanis_guard=bool(v['artanis_guard']);c.dark_container=bool(v['dark_container']);c.war_pig_warps=v['war_pig_warps']
            custom=array(offset+D['custom'],26).tolist();c.custom=custom[:21]
            c.custom2,c.custom3,c.custom4,c.custom5,c.custom6=custom[21:]
            c.rules=tuple(CardRules(int(r[0]),tuple(map(int,r[2:2+r[1]]))) for r in array(offset+D['roles'],6*v['role_count']).reshape(-1,6))
            return c
        state=native.state
        for name in ('round','steps','done','next_shop_id','next_board_id','last_choice_id'):setattr(state,name,w(name))
        native.turn_steps=w('turn_steps');native.forced_turns=w('forced_turns')
        hero=w('hero');state.hero=NAMES[hero-1] if hero else ''
        state.phase=('shop','end','start')[w('phase')]
        state.packs=tuple(i for i in range(1,13) if w('pack_mask')&(1<<i))
        state.shop=array(W['shop'],15).tolist();state.shop_ids=array(W['shop_ids'],15).tolist()
        for name,index in self.env.metadata.players.items():
            value=float(array(W['player']+index*4,1,np.float32)[0]);state.player[name]=int(value) if value.is_integer() else value
        for name,index in self.env.metadata.positions.items():
            values=array(W['positions']+index*4,len(native.rules.observation_defaults['positions'][name]),np.float32)
            state.positions[name]=[int(v) if float(v).is_integer() else float(v) for v in values]
        state.hero_state={name:scalar(W['hero_state']+index*4) for name,index in self.env.metadata.hero_fields.items()}
        state.hero_units=[self.units[int(u)] if u else '' for u in array(W['hero_units'],state.hero_state['science_count'],np.uint16)]
        state.hero_stock=array(W['hero_stock'],state.hero_state['medivac_count']).tolist()
        state.hero_catalog=[tuple(map(int,r)) for r in array(W['hero_catalog'],150).reshape(50,3)] if state.hero=='亚顿之矛' else []
        state.hero_offers=array(W['hero_offers'],5).tolist() if state.hero=='亚顿之矛' else []
        state.board=[None]+[card(W['board']+s*D['size']) for s in range(1,8)]
        state.retired_cards={s:c for s in range(1,8) if (c:=card(W['retired']+s*D['size'])) is not None}
        state.temporary_units=[Unit(self.units[int(u)]) for u in array(W['temporary_units'],w('temporary_count'),np.uint16)]
        state.hero_purchased={int(i) for i in np.flatnonzero(array(W['hero_purchased'],301,np.uint8))}
        for name in ('operations','previous_operations'):setattr(state,name,dict(zip(('refresh','enter','sell','triple'),array(W[name],4).tolist())))
        state.upgrade_counts=array(W['upgrade_counts'],101).tolist()
        state.round_scores={r:float(array(W['round_scores']+4*(r % TRAINING_ROUNDS),1,np.float32)[0]) for r in range(1,state.round+int(state.done))}
        selection=array(W['selection'],11);state.selection=PositionSelection(tuple(selection[1:9].tolist()),'deploy',int(selection[9]),int(selection[10])) if selection[0] else None
        target=array(W['target'],4);state.target=TargetRequest(int(target[0]),list(TargetKind)[target[1]-1],'',bool(target[2])) if target[1] else None
        state.target_slots=tuple(s for s in range(1,8) if target[3]&(1<<s))
        state.target_queue=[TargetRequest(int(t[0]),list(TargetKind)[t[1]-1],'',bool(t[2]))
                            for t in array(W['target_queue'],w('target_count')*4).reshape(-1,4)]
        state.mobilized_units=[self.units[int(u)] for u in array(W['mobilized_units'],w('mobilized_count'),np.uint16)]
        state.narud_destroyed=set(map(int,np.flatnonzero(array(W['narud_destroyed'],301,np.uint8))))
        state.greedy_data={}
        for timing in ('start','end'):
            queue=[]
            for i,r in enumerate(array(W[timing+'_rewards'],w(timing+'_count')*5).reshape(-1,5)):
                kind,template,remaining,serial,origin=map(int,r)
                key=(0 if timing=='start' else 40)+i
                queue.append(PendingReward('greedy' if kind==2 else 'dehaka_discover',key,serial,origin))
                if kind==2:state.greedy_data[key]=(template,remaining,serial)
            setattr(state,'round_'+timing+'_rewards',queue)
        state.choices=[]
        for id in array(W['choice_order'],w('choice_count')):
            offset=W['choices']+int(id)*Q['size'];count=scalar(offset+Q['count'])
            options=[]
            for r in array(offset+Q['options'],count*8).reshape(-1,8):
                mode=('', 'd','dd','1','next','evolution')[r[5]]
                if mode=='evolution':mode=self.units[int(r[6])]+'|'+self.units[int(r[7])]
                options.append(ChoiceOption(*map(int,r[:5]),value_string=mode))
            c=CardChoice(int(id),scalar(offset+Q['round']),(),linked=scalar(offset+Q['linked']),linked2=scalar(offset+Q['linked2']),
                selected=scalar(offset+Q['selected']),return_unselected=bool(scalar(offset+Q['return_unselected'])),options=tuple(options),row_memory=tuple(options),
                footer=('', 'decline_upgrade','hero_evolution_refresh','hero_cancel','hero_medivac_decline')[scalar(offset+Q['footer'])],purpose=PURPOSES[scalar(offset+Q['purpose'])],
                role_index=scalar(offset+Q['role_index']),role_template=scalar(offset+Q['role_template']))
            state.choices.append(c)
        native.pool.remaining=array(W['remaining'],301).tolist()
        native.pool.buckets=[[] for _ in range(24)]
        for id,count in enumerate(native.pool.remaining):
            if count:
                template=native.rules.templates[id]
                native.pool.buckets[4*(template.tier-1)+template.race].extend([id]*count)
        native.invalidate_step_scores()
        return native

    def observation(self,row):
        L=self.layout;W=L['World'];D=L['Card'];Q=L['Choice'];meta=self.env.metadata
        def a(offset,n,dtype=np.int32):return np.frombuffer(row,dtype,count=n,offset=offset)
        def w(key):return int(a(W[key],1)[0])
        sel=a(W['selection'],11);target=a(W['target'],4)
        values=[w('round'),w('hero'),w('turn_steps'),w('choice_count'),sel[0],target[1],target[0],target[3],sel[9],sel[10],w('start_count'),w('end_count'),w('temporary_count'),w('highest_hatched'),w('pack_mask'),w('done')]
        values.extend(a(W['player'],len(meta.players),np.float32));values.extend(a(W['positions'],len(meta.arrays['position_defaults']),np.float32));values.extend(a(W['hero_state'],len(meta.hero_fields)))
        values.extend(a(W['operations'],4));values.extend(a(W['previous_operations'],4));values.extend(sel[2:9]);values.extend([0]*13)
        templates=np.zeros(31,np.int32);templates[:14]=a(W['shop']+4,14)
        units=np.zeros((7,200),np.int16)
        for s in range(1,8):
            off=W['board']+s*D['size'];c=np.zeros(95,np.float32)
            if a(off+D['present'],1)[0]:
                names=('present','tier','race','identity','subtype','flags','behavior','unit_count')
                c[:8]=[a(off+D[k],1)[0] for k in names];c[8:34]=a(off+D['custom'],26)
                for u in a(off+D['upgrades'],int(a(off+D['upgrade_count'],1)[0])):c[34+u]+=1
                roles=a(off+D['roles'],int(a(off+D['role_count'],1)[0])*6).reshape(-1,6)
                for i,r in enumerate(roles):c[75+5*i:80+5*i]=np.concatenate((r[:1],r[2:]))
                if len(roles)<4 and a(off+D['artanis_guard'],1)[0]:
                    c[75+5*len(roles)]=ARTANIS_GUARD_ROLE_ID
                count=int(c[7]);units[s-1,:count]=a(off+D['units'],count,np.uint16)
                templates[13+s]=max(0,int(a(off+D['template_id'],1)[0]))
            values.extend(c)
        choices=np.zeros((10,8),np.int32)
        if w('choice_count'):
            id=int(a(W['choice_order'],1)[0]);off=W['choices']+id*Q['size'];count=int(a(off+Q['count'],1)[0])
            choices[:count]=a(off+Q['options'],count*8).reshape(-1,8)
            for i,r in enumerate(choices):templates[21+i]=max(0,int(r[1])) if r[0]==1 else 0
        values.extend(choices.flatten());values=np.array(values,np.float32)
        features=(np.sign(values)*np.log1p(np.abs(values))*.2).astype(np.float16)
        if self.env.unit_encoding=='descriptors':
            counts=np.maximum((units!=0).sum(1),1)
            means=self.descriptors[units].sum(1)/counts[:,None]
            features=np.concatenate((features,means.flatten().astype(np.float16)))
            units=units[:,:4]
        return features,templates,units.flatten()


def action_id(action):
    bases={'buy':3,'reserve':11,'sell':19,'upgrade_card':26,'position':33,'play':40,'sell_reserve':46,'choose':52}
    return bases[action.kind]+action.index if action.kind in bases else {'end_turn':0,'refresh':1,'upgrade_tavern':2,'freeze':3,'choice_button':63,'hero_skill':64}[action.kind]
