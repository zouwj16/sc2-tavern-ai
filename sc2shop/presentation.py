"""Auditable map functions removed from the headless execution path.

These functions render labels, dialogs, sounds or animations. Logical card
creation, effect dispatch, choice construction and counters are NOT replaced.
"""
VOID_FUNCTIONS = '''
gf_发送Debug消息
gf_发送全局Debug消息
gf_发送提示消息
gf_发送简单错误提示
gf_刷新酒馆等级信息对话框
gf_刷新地面文本及即时提示
gf_重新加载卡牌头顶标记对话框
gf_刷新商品地面图案
gf_刷新锁定解锁显示效果
gf_更新刷新陈列商品按钮
gf_刷新晶体矿信息对话框
gf_刷新瓦斯信息对话框
gf_重新加载玩家信息
gf_显示隐藏玩家信息对话框
gf_在点创建购买成功效果
gf_在点创建出售成功效果
gf_在点创建获得效果
gf_播放三连语音
gf_找不到牌语音
gf_重新判断三连提示效果
gf_ShowOrRefreshCardDialogForACard
gf_为暂存卡牌或陈列商品摧毁卡牌说明对话框
gf_DestroyAllUnitExplainationDialogForAGoodOrKeptCard
gf_隐藏卡牌对话框
gf_重新加载航道站信息
gf_为上场卡牌摧毁卡牌说明对话框
gf_重新加载指定上场卡牌的卡牌头顶标记对话框
gf_刷新卡牌对话框
gf_卡牌全景展示刷新
gf_为上场卡牌展示单位入场动画与单位说明对话框手动修正
gf_绘制并显示选择对话框
gf_显示隐藏应用效果对话框
gf_展示单位抬高动画
gf_在点创建部署成功效果
gf_修正展示单位颜色
gf_执行发送特殊消息
gf_发送简单特殊消息
gf_重新加载瓦斯信息玩家
gf_精英化特效
gf_重新加载指定商品卡牌的卡牌头顶标记对话框
gf_在点创建BUFF获得效果
gf_在点创建黑暗注入效果
gf_在点创建任务进展效果
gf_在点创建任务完成效果
gf_在点创建自定义颜色的类任务完成效果
gf_在点创建研发完成效果
gf_展示单位入场动画
gf_将卡牌对话框附着到对应单位上
gf_为单位添加单位说明标记
gf_刷新角色技能对话框
gf_更新角色技能对话框
gf_更新角色技能进度只在按钮禁用时显示
gf_更新角色技能进度总是显示
gf_更新角色技能进度2
'''.strip().splitlines()


def install(runtime):
    # These two visual helpers contain a real projection-change event BEFORE
    # their animation/Wait. Preserve that event; omit only the actor sequence.
    for name in ('gf_虚空投影层数增加特效', 'gf_虚空投影层数减少特效'):
        runtime.override(name, lambda player, card: runtime.call(
            'gf_卡牌自身虚空投影层数变更特效检验', player, card))
    # The three completion effects above only play sound/create, tint and
    # destroy a model after Wait(3). Quest progress and rewards are applied
    # by their callers and MUST still execute (readable source 70397–70485).
    for name in VOID_FUNCTIONS:
        if runtime.name(name) in runtime.program.functions:
            runtime.override(name, lambda *args: None)
    def display_group(player,card,point,*args):
        return [{'type':card['lv_unitType'][i],'owner':player,'position':point or (0.0,0.0),
                 'custom':{},'behaviors':{'Hallucination':1} if card['lv_unitType2'][i] else {},'alive':True} for i in range(1,card['lv_units']+1)]
    runtime.override('gf_CreatDisplayUnitGroupIntoMapAccordingToACard_ReturnUnitGroup',display_group)
    runtime.override('gf_由卡牌生成暂存卡牌或陈列商品的展示单位组到地图并返回单位组',display_group)
    def add_display(player,slot,unit,animation,count,center,hallucination,*args):
        group=[{'type':unit,'owner':player,'position':(0.,0.),'custom':{},'behaviors':{'Hallucination':1} if hallucination else {},'alive':True} for _ in range(count)]
        target=runtime.get('gv_玩家上场卡牌的展示单位组')[player][slot]
        if target is None:
            runtime.get('gv_玩家上场卡牌的展示单位组')[player][slot]=[]
            target=runtime.get('gv_玩家上场卡牌的展示单位组')[player][slot]
        runtime.host.call('UnitGroupAddUnitGroup',target,group)
        return group
    runtime.override('gf_为上场卡牌添加展示单位并返回单位组',add_display)
    def remove_display(player,slot,unit,animation,count,hallucination):
        group=runtime.get('gv_玩家上场卡牌的展示单位组')[player][slot]
        removed=0
        for u in list(reversed(group or [])):
            if (unit in ('Anyunit','Allunits') or u['type']==unit) and bool(u['behaviors'].get('Hallucination'))==hallucination:
                runtime.host.call('UnitRemove',u)
                runtime.host.call('UnitGroupRemove',group,u)
                removed+=1
                if count!=-1 and removed>=count:break
    runtime.override('gf_为上场卡牌移除展示单位2',remove_display)
    # Execute the original target filter and state changes up to its first
    # dialog-rendering call. Everything after that point draws controls.
    from .galaxy import Return
    name=runtime.name('gf_StartSelectPosition')
    def start_position(*args):
        local={p[1]:v for p,v in zip(runtime.program.functions[name][1],args)}
        try:
            for stmt in runtime.program.body(name)[1]:
                if stmt[0]=='expr' and stmt[1][0]=='call' and stmt[1][1]==('var','lib1_gf_CreateDialogueBoxWithCustomBackground'):
                    break
                runtime.vm.execute(stmt,local)
        except Return:return
    runtime.override('gf_StartSelectPosition',start_position)
    def cancel_selection(player):
        runtime.get('gv_玩家已选择的卡牌')[player]=0
        runtime.get('gv_玩家已选择的陈列商品')[player]=0
    runtime.override('gf_取消卡牌选择',cancel_selection)
