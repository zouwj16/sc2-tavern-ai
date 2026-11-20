"""Permanent public evaluation balance, independent of training interventions."""
from copy import deepcopy

PROTOCOL = 'public-battlecruiser600-duskwing500-hyperion1-20261120-v1'
UNIT_VALUES = {'HybridGeneral': 2000, 'Battlecruiser': 600, 'Battlecruiser2': 600, 'DuskWing': 500}
PARAMETERS = {'kerrigan_queen_bonus': 15000,
              'hyperion_full_count': 1,
              'crowd_enabled_HunterKiller': 0, 'crowd_enabled_Ravager2': 0,
              'crowd_enabled_Stalker': 0, 'crowd_enabled_StalkerPurifier': 0}


def permanent_scoring(config):
    from sc2shop.native.live_rules import empty_plan, normalize, effective, digest
    from sc2shop.native.rules import load_rules
    config = dict(config)
    document = config.get('live_rules_effective')
    if document is None:
        document, _ = effective(normalize(empty_plan(), load_rules()), 0, load_rules())
    document = deepcopy(document)
    document.pop('card_race_multipliers',None)
    document.pop('card_multipliers',None)
    document.pop('banned_card_sales',None)
    for key in ('reward_values', 'permanent_values'):
        document.setdefault(key, {}).update(UNIT_VALUES)
    for key in ('reward_parameters', 'permanent_reward_parameters'):
        document.setdefault(key, {}).update(PARAMETERS)
    document['revision'] = digest({k: v for k, v in document.items() if k != 'revision'})
    config['live_rules_effective'] = document
    config['evaluation_scoring_protocol'] = PROTOCOL
    return config


def evaluation_profile(config, run):
    """Read a separately published evaluation plan between complete events."""
    import json
    from pathlib import Path
    from sc2shop.rl.evaluation_pool import formal_pool
    from sc2shop.native.live_rules import normalize, effective, digest
    from sc2shop.native.rules import load_rules
    profile = formal_pool(config)
    path = Path(run) / 'evaluation_rules.json'
    if not path.exists():
        return profile
    rules = load_rules()
    plan = normalize(json.loads(path.read_text('utf8')), rules)
    overlay, _ = effective(plan, 0, rules)
    document = profile['live_rules_effective']
    for key in ('reward_values', 'permanent_values', 'reward_parameters',
                'permanent_reward_parameters', 'buff_coefficients', 'permanent_buff_coefficients'):
        document.setdefault(key, {}).update(overlay.get(key, {}))
    if overlay.get('round_score_weights') is not None:
        profile['round_score_weights'] = overlay['round_score_weights']
        document['round_score_weights'] = overlay['round_score_weights']
    profile['evaluation_plan_revision'] = plan['revision']
    document['plan_revision'] = plan['revision']
    document['plan_sha256'] = overlay['plan_sha256']
    document['revision'] = digest({k: v for k, v in document.items() if k != 'revision'})
    return profile
