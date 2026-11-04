import os
from pathlib import Path

import pytest
from sc2shop.galaxy import Program,VM
from scripts.map_policy.v4.difficulty_badge import install
from scripts.map_policy.v4.adapters.source import function_body,block_end


ADD='gf_E6B7BBE58AA0E5B8B8E9A9BBE8A2ABE58AA8E68F90E7A4BA'
DELETE='gf_E588A0E999A4E4B880E4B8AAE5B8B8E9A9BBE8A2ABE58AA8E68F90E7A4BA'
REFRESH='gf_E588B7E696B0E5B8B8E9A9BBE8A2ABE58AA8E68F90E7A4BAE5AFB9E8AF9DE6A186'
STORE='gv_e78EA9E5AEB6E79A84E5B8B8E9A9BBE8A2ABE58AA8E68F90E7A4BA'
WATCH='gv_e78EA9E5AEB6E8A782E79C8BE79A84E5AFB9E8B1A1'
GROUP='gv_e6B8B8E78EA9E78EA9E5AEB6OBE78EA9E5AEB6'
COUNT='gv__E5B8B8E9A9BBE8A2ABE58AA8E68F90E7A4BAE698BEE7A4BAE4B8AAE695B0'
STRUCT='gs_E5B8B8E9A9BBE8A2ABE58AA8E68F90E7A4BA'
ICON='lv_e59BBEE6A087'
DETAIL='lv_e58685E5AEB9'


def machine(tmp_path):
    src='fixed gv_SC2NNDifficultyStrength;\nvoid '+ADD+' (int p,string id,text title,text detail,string icon,string border,bool stack);'
    template=(Path(__file__).resolve().parents[2]/'scripts/map_policy/v4/difficulty_runtime.galaxy').read_text('utf8')
    presentation=install(template,{ADD:'gf_添加常驻被动提示'},src)
    assert install(presentation,{ADD:'gf_添加常驻被动提示'},src)==presentation
    if os.environ.get('SC2_BADGE_DEV'):
        dev=Path(os.environ['SC2_BADGE_DEV']);src=(dev/'MapScript.galaxy').read_text('utf-8-sig')
        presentation=(dev/'SC2NN/Difficulty.galaxy').read_text('utf8')
    code='fixed gv_SC2NNDifficultyStrength;int c_invalidDialogId=-1;int c_messageAreaSubtitle;int[17] n4_difficultyDialog;\n'
    code+='\n'.join(function_body(presentation,name)[2] for name in ('N4DifficultyShowBadge','N4DifficultyDestroyPanels'))
    native=bool(os.environ.get('SC2_BADGE_DEV'))
    if native:
        start=src.index('struct '+STRUCT+' {');end=block_end(src,src.index('{',start))
        code=src[start:end]+';\n'+f'const int {COUNT}=44;\n{STRUCT}[17][45] {STORE};\nint[17] {WATCH};\nplayergroup {GROUP};\n'+code
        code+='\n'+function_body(src,ADD)[2]+'\n'+function_body(src,DELETE)[2]
        assert src.index('void '+ADD+' (')<src.index('include "SC2NN/EditorBridge";')
    p=tmp_path/'difficulty-badge.galaxy';p.write_text(code,'utf8');vm=VM(Program(p),None)
    records={};refreshes=[];destroyed=[]
    def add(player,id,title,detail,icon,border,stack):
        assert not stack
        records[player,id]=dict(title=title,detail=detail,icon=icon)
    vm.overrides.update(StringToText=lambda s:s,FixedToText=lambda v,n:f'{v:.{n}f}',
        PlayerGroupAll=lambda:0,DialogDestroy=lambda id:destroyed.append(id),UIDisplayMessage=lambda *args:None)
    if native:
        vm.overrides.update(PlayerGroupNextPlayer=lambda group,previous:next((i for i in range(1,10) if i>previous),-1))
        vm.overrides[REFRESH]=lambda player:refreshes.append(player)
        for player in range(1,17):
            vm.globals[WATCH][player]=player if player<=8 else 2
            for i in range(1,45):vm.globals[STORE][player][i].fields['lv_id']=''
        vm.globals[STORE][1][1].fields['lv_id']='Greedy17'
    else:vm.overrides[ADD]=add
    for i in range(1,9):vm.globals['n4_difficultyDialog'][i]=-1
    def badge(player):
        if native:
            hints=[r.fields for r in (vm.globals[STORE][player][i] for i in range(1,45)) if r.fields['lv_id']=='SC2NNDifficulty']
            assert len(hints)==1
            return dict(icon=hints[0][ICON],detail=hints[0][DETAIL])
        return records[player,'SC2NNDifficulty']
    return vm,badge,refreshes,destroyed


@pytest.mark.parametrize('level,icon',[(1,'gold'),(2,'platinum'),(3,'diamond'),(4,'master'),(5,'grandmaster')])
def test_five_selected_native_icons(tmp_path,level,icon):
    vm,badge,_,_=machine(tmp_path);vm.globals['gv_SC2NNDifficultyStrength']=(level-1)/4
    vm.call('N4DifficultyShowBadge')
    for player in range(1,9):
        assert badge(player)['icon']==f'Assets\\Textures\\ui_battlenet_glue_icons_league_{icon}.dds'
        assert badge(player)['detail']==f'{level:.2f} 级'


@pytest.mark.parametrize('level,icon',[(1.49,'gold'),(1.5,'platinum'),(2.5,'diamond'),(3.25,'diamond'),(3.5,'master'),(4.5,'grandmaster')])
def test_fraction_kept_in_tooltip_and_game_state(tmp_path,level,icon):
    vm,badge,_,_=machine(tmp_path);strength=(level-1)/4;vm.globals['gv_SC2NNDifficultyStrength']=strength
    vm.call('N4DifficultyShowBadge')
    assert badge(1)['icon'].endswith('_'+icon+'.dds')
    assert badge(1)['detail']==f'{level:.2f} 级'
    assert vm.globals['gv_SC2NNDifficultyStrength']==strength


def test_panel_close_publishes_badge_without_stacking(tmp_path):
    vm,badge,refreshes,destroyed=machine(tmp_path)
    vm.globals['n4_difficultyDialog'][2]=42
    vm.call('N4DifficultyDestroyPanels');assert destroyed==[42]
    vm.globals['gv_SC2NNDifficultyStrength']=1.
    vm.call('N4DifficultyDestroyPanels')
    assert badge(1)['icon'].endswith('_grandmaster.dds')
    if os.environ.get('SC2_BADGE_DEV'):
        assert 9 in refreshes # Map OB watching player 2 gets the same native hint.
        assert vm.globals[STORE][1][1].fields['lv_id']=='Greedy17'
