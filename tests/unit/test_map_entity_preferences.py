import re
from pathlib import Path
import pytest
from sc2shop.galaxy import Program,VM
from sc2shop.native.heroes import IDS, SUPPORTED_NAMES
from scripts.map_policy.entity.lobby import apply_preferences, preferred_hero
from scripts.map_policy.v4.adapters.source import function_body


def test_measured_preferences_replace_the_old_registry_for_all_supported_heroes(tmp_path):
    enums={name:[f'Hero{index}'] for name,index in IDS.items()}
    declarations='\n'.join(f'const int Hero{i}={i+100};' for i in IDS.values())
    ranking={'rows':[dict(hero=name,rank=len(SUPPORTED_NAMES)-index) for index,name in enumerate(SUPPORTED_NAMES)], 'latest_used_update':123}
    config='// 英雄偏好排名沿用此前生产配置。\n'
    config+='\n'+'\n'.join(f'const int c_sc2nnHeroRank{i} = {i};' for i in range(1,50))
    runtime='void N5HeroRegistry () { N5RegisterHeroes63(); }\n'+preferred_hero()
    runtime,config=apply_preferences(runtime,config,ranking,enums,{},declarations)
    assert len(re.findall(r'const int c_sc2nnHeroRank\d+ =',config))==len(SUPPORTED_NAMES)
    assert 'N5RegisterHeroes63();' not in runtime
    assert '%63' in function_body(runtime,'N4PreferredHero')[2]
    path=tmp_path/'preferences.galaxy';path.write_text(declarations+'\n'+config+'\n'+function_body(runtime,'N5HeroRegistry')[2],encoding='utf8')
    vm=VM(Program(path),None);actual={}
    vm.overrides.update(DataTableSetInt=lambda scope,key,value:actual.__setitem__(key,value),
        DataTableSetBool=lambda *args:None,IntToString=str)
    vm.call('N5HeroRegistry')
    for name,index in IDS.items():
        assert actual[f'N4/hero/{index+100}']==index
        assert actual[f'N4/rank/{index+100}']==(len(SUPPORTED_NAMES)+1-index if name in SUPPORTED_NAMES else 0)
    assert set(actual[f'N4/test-hero/{i}'] for i in range(len(SUPPORTED_NAMES)))=={IDS[name] for name in SUPPORTED_NAMES}


def test_incomplete_preference_measurement_is_rejected():
    with pytest.raises(ValueError,match='every supported hero'):
        apply_preferences('','',{'rows':[dict(hero='工蜂',rank=1)]},{},{},'')
