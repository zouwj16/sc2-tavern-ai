"""Exercise real Galaxy inventory reads against the native hero-memory payload."""
import hashlib
import re
import numpy as np
import torch
from sc2shop.gpu.tables import compile_tables
from sc2shop.gpu.hero_memories import rows,BASE,size
from sc2shop.gpu.structured_policy import make_policy


def test_inventory_unknown_unit_cannot_silently_disappear():
    from types import SimpleNamespace
    from sc2shop.gpu.runtime import DeviceStorage
    p=243;device=SimpleNamespace(policy_units=p,unknown_units=torch.tensor(False))
    units=torch.zeros(1,7*p+20,dtype=torch.uint8)
    templates=torch.zeros(1,BASE+size(p),dtype=torch.int32)
    DeviceStorage.track_vocabulary(device,units,templates)
    assert not device.unknown_units
    templates[0,BASE]=1
    DeviceStorage.track_vocabulary(device,units,templates)
    assert device.unknown_units


def test_galaxy_memory_reader_matches_native_integer_payload(tmp_path):
    from scripts.map_policy.entity.heroes63 import memory_reader
    from sc2shop.galaxy import Program,VM
    from sc2shop.rl.native_environment import NativeTrainingEnv
    tables=compile_tables();p=len(tables.arrays['policy_unit_ids'])
    prefix=f'''int[{BASE+size(p)}] n5_templates;string n4_adapterError;
int[17] gv_科学球已记录单位数量;string[17][201] gv_科学球已记录单位;
int[17] gv_医疗机记录数量_存储卡牌;int[17][501] gv_医疗机记录卡牌模板索引_储存卡牌;
int[17] gv_玩家利用的临时卡牌数量;
struct Temporary {{int lv_units;string[201] lv_unitType;}};Temporary[17][10] gv_tempCard;
int[17][6] gv_亚顿之矛兑换内容索引;
struct Offer {{int lv_类型;int lv_值;int lv_费用;}};
Offer[51] gv_亚顿之矛已设计兑换内容;
const int ge_亚顿之矛兑换内容类型_获得卡牌=1;
const int ge_亚顿之矛兑换内容类型_获得升级=3;
'''
    source=prefix+memory_reader(p,5)
    names={name:'test_'+hashlib.sha256(name.encode()).hexdigest()[:12]
           for name in re.findall(r'\b\w+\b',source) if not name.isascii()}
    source=re.sub(r'\b\w+\b',lambda m:names.get(m[0],m[0]),source)
    path=tmp_path/'memories.galaxy';path.write_text(source,encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals
    def field(name):return g[names.get(name,name)]
    vm.overrides['N4ModelTemplate']=lambda value:value-1000
    vm.overrides['N5MenuUnitIndex']=lambda name:int(tables.arrays['policy_unit_index'][tables.units[name]])
    for hero,id in [('科学球',51),('医疗运输机',55),('亚顿之矛',60),('王虫',56)]:
        env=NativeTrainingEnv(hero=hero);env.reset(3)
        if id==51:
            env.state.hero_units=['Marine','', 'Marine','Viper']
            field('gv_科学球已记录单位数量')[1]=4
            for i,u in enumerate(env.state.hero_units,1):field('gv_科学球已记录单位')[1][i]=u
        if id==55:
            env.state.hero_stock=[23,23,48,151]
            field('gv_医疗机记录数量_存储卡牌')[1]=4
            for i,t in enumerate(env.state.hero_stock,1):field('gv_医疗机记录卡牌模板索引_储存卡牌')[1][i]=t+1000
        if id==60:
            env.state.hero_catalog=[(1,48,6),(3,11,30),(1,151,18),(3,40,30),(1,23,6)]
            env.state.hero_offers=[0,1,2,3,4]
            for i,(kind,value,cost) in enumerate(env.state.hero_catalog,1):
                field('gv_亚顿之矛兑换内容索引')[1][i]=i
                offer=field('gv_亚顿之矛已设计兑换内容')[i]
                offer[names['lv_类型']]=kind;offer[names['lv_值']]=value+1000 if kind==1 else value;offer[names['lv_费用']]=cost
        if id==56:
            from sc2shop.native.state import Unit
            env.state.temporary_units=[Unit('Marine'),Unit('Marine'),Unit('Viper')]
            group=field('gv_tempCard')[1][0];group['lv_units']=3
            for i,u in enumerate(env.state.temporary_units,1):group['lv_unitType'][i]=u.type
        vm.overrides['N5NativeHeroId']=lambda player,id=id:id
        assert vm.call('N5ReadHeroMemories',1)
        actual=np.array([g['n5_templates'][i] for i in range(BASE,BASE+size(p))])
        np.testing.assert_array_equal(actual,rows(env.state,tables))
