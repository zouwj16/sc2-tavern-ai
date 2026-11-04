"""Repeated ordered roles are resolved by executed native program position."""
from pathlib import Path
from sc2shop.galaxy import Program,VM


def machine(tmp_path):
    code='''struct Card {string lv_specialString;};
Card[301] gv_所有卡牌模板;
int[301] n4_effectToken;int[301] n4_actualTemplate;
int n4_ruleCount;string[16] n4_ruleTokens;string[16] n4_rulePrograms;
int[4] n5_roleIds;int[4] n5_roleVariantCounts;int[4][4] n5_roleVariants;int n5_roleCount;
string n4_adapterError;string n4_warpProgram;
'''+Path('scripts/map_policy/entity/role_spans.galaxy.in').read_text('utf8')
    code=code.replace('gv_所有卡牌模板','gv_templates').replace('gf_获得子特效字符串数量','CountEffects')
    path=tmp_path/'spans.galaxy';path.write_text(code,encoding='utf8')
    vm=VM(Program(path),None);g=vm.globals
    vm.overrides.update(N4Canonical=lambda s:s,N4TokenCode=lambda i:f'{i:04d}',
        IntToString=str,StringLength=len,StringSub=lambda s,a,b:s[max(0,a-1):max(0,b)],
        CountEffects=lambda s:s.count(','),
        DataTableGetInt=lambda _,key:{'N4/branch/146/1':201,'N4/branch/146/2':202}.get(key,0))
    for model in (87,137,146):g['n4_effectToken'][model]=model;g['n4_actualTemplate'][model]=model
    g['gv_templates'][137]['lv_specialString']='mobilize,collect,'
    g['gv_templates'][87]['lv_specialString']=''
    g['gv_templates'][146]['lv_specialString']='council,'
    g['n4_ruleCount']=2
    for i,(token,program) in enumerate((('01460201','branch1,'),('01460202','branch2a,branch2b,'))):
        g['n4_ruleTokens'][i]=token;g['n4_rulePrograms'][i]=program
    g['n4_warpProgram']='warp,'
    return vm


def test_duplicate_programs_and_empty_roles_keep_their_own_index(tmp_path):
    vm=machine(tmp_path);g=vm.globals;g['n5_roleCount']=3
    for i,model in enumerate((137,87,137)):g['n5_roleIds'][i]=model
    program='mobilize,collect,mobilize,collect,'
    assert [vm.call('N5RoleForProgramOrdinal',program,i) for i in range(1,6)]==[0,0,2,2,-1]
    assert vm.call('N5RoleForProgramOrdinal',program,0)==-1


def test_council_combined_variants_and_repeated_roles(tmp_path):
    vm=machine(tmp_path);g=vm.globals;g['n5_roleCount']=2
    for i in range(2):g['n5_roleIds'][i]=146
    g['n5_roleVariantCounts'][0]=2;g['n5_roleVariants'][0][0]=1;g['n5_roleVariants'][0][1]=2
    g['n5_roleVariantCounts'][1]=1;g['n5_roleVariants'][1][0]=1
    program='branch1,branch2a,branch2b,branch1,'
    assert [vm.call('N5RoleForProgramOrdinal',program,i) for i in range(1,5)]==[0,0,0,1]


def test_trailing_flags_and_added_warp_are_not_assigned_to_last_role(tmp_path):
    vm=machine(tmp_path);g=vm.globals;g['n5_roleCount']=1;g['n5_roleIds'][0]=137
    program='mobilize,collect,DarkContainer,warp,'
    assert vm.call('N5RoleForProgramOrdinal',program,2)==0
    assert vm.call('N5RoleForProgramOrdinal',program,3)==-1
    assert vm.call('N5RoleForProgramOrdinal',program,4)==-1


def test_fusion_preserves_non_role_instructions_between_sources(tmp_path):
    vm=machine(tmp_path);g=vm.globals;g['n5_roleCount']=2
    g['n5_roleIds'][0]=137;g['n5_roleIds'][1]=146
    program='mobilize,collect,warp,DarkContainer,council,'
    assert [vm.call('N5RoleForProgramOrdinal',program,i) for i in range(1,6)]==[0,0,-1,-1,1]


def test_mismatched_program_never_returns_an_apparently_valid_prefix(tmp_path):
    vm=machine(tmp_path);g=vm.globals;g['n5_roleCount']=2
    g['n5_roleIds'][0]=137;g['n5_roleIds'][1]=146
    assert vm.call('N5RoleForProgramOrdinal','mobilize,collect,unknown,',1)==-1
    assert g['n4_adapterError']=='ordered role/program mismatch'
    g['n5_roleCount']=1
    assert vm.call('N5RoleForProgramOrdinal','mobilize,collect,unknown,',1)==-1
    assert g['n4_adapterError']=='unmapped role program suffix'
