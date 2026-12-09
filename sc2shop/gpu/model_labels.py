"""Human-readable architecture labels for training run metadata."""


def model_label(architecture):
    kind = architecture.get('kind', '')
    if 'hybrid' in kind:
        label = '混合实体'
    elif 'related' in kind:
        label = '关联实体'
    elif 'entity' in kind:
        label = '完整实体'
    elif 'mlp' in kind:
        label = '全连接'
    else:
        label = '结构化网络'
    if '-distvalue-' in kind:
        label += ' · 51分箱分布价值'
    elif '-resvalue-' in kind:
        label += ' · 残差独立价值'
    elif '-value-' in kind:
        label += ' · 独立价值'
    if '-counts-' in kind or '-countdense-' in kind:
        label += ' · 全单位计数'
    if '-menuvocab-' in kind:
        label += ' · 精确菜单单位'
    if '-herofilm-' in kind:
        label += ' · 英雄FiLM'
    if '-roleids-' in kind:
        label += ' · 有序融合ID'
    if '-semantic-' in kind:
        label += ' · 卡牌属性与单位结构'
    parameters = architecture.get('parameters')
    if parameters:
        label += f' · {parameters / 10000:.0f}万'
    return label


def rl_label(architecture, profile, epochs=1, online_exit=None):
    """Stable PPO title: keep distinguishing settings, with architecture in metadata."""
    parts = []
    kind = (architecture or {}).get('kind', '')
    if '-distvalue-' in kind:
        parts.append('51分箱分布价值')
    elif '-resvalue-' in kind:
        parts.append('残差独立价值')
    if online_exit:
        parts.append(f"在线PUCT-ExIt({online_exit.get('parallel', 4)}x{online_exit.get('simulations', 32)})")
    if epochs != 1:
        parts.append(f'{epochs}epoch')
    entropy = profile.get('entropy', 0)
    if not entropy:
        parts.append('熵为0')
    else:
        parts.append(f"{'分层熵' if profile.get('hierarchical_entropy') else '普通熵'}{entropy:g}")
    return ' · '.join(parts)
