"""Typed scheduled economy rewards and their legacy observation labels.

Labels are rendered for observations only and are never parsed or executed.
The index stack preserves observable callback parameters in the old schema.
"""
from .state import PendingReward, UnsupportedRule
from .targets import metadata_name


def allocate(env):
    if not env.state.reward_indices:
        raise UnsupportedRule('scheduled reward capacity exceeded')
    return env.state.reward_indices.pop()


def schedule(env, timing, kind, payload=0, origin=0):
    queue = env.state.round_start_rewards if timing == '开始' else env.state.round_end_rewards
    if len(queue) >= 40:
        return False
    queue.append(PendingReward(kind, payload, allocate(env), origin))
    env.state.player['gv_玩家已经存在的回合' + timing + '奖励字符串数量'] += 1
    return True


def display(reward, timing):
    trigger = ('gt_奖励触发器_德哈卡回合开始检验新_Func' if reward.kind == 'dehaka_discover'
               else 'gt_奖励触发器_贪得无厌回合' + timing + '检验_Func')
    prefix = 'ST' if timing == '开始' else 'ET'
    return ('[' + prefix + ']Normal_WERS_True_NoNeedPosition_RunTrigger.'
            + metadata_name(trigger).replace('_', '$') + '.false.' + str(reward.payload)
            + ',[' + prefix + '2][P1]' + str(reward.origin) + '[P2]')
