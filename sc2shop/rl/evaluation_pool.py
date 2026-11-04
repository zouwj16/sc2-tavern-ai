"""Evaluation always uses the map's ordinary card quantities and availability."""
from copy import deepcopy


def formal_pool(config):
    from sc2shop.rl.evaluation_scoring import permanent_scoring
    config = permanent_scoring(config)
    config = dict(config, banned_cards=None)
    # Pool plugins are training interventions; keep any unrelated operations.
    plugins = []
    for plugin in config.get('interventions') or []:
        operations = [op for op in plugin['operations'] if op['type'] != 'card_pool_copies']
        if operations:
            plugins.append(dict(plugin, operations=operations))
    config['interventions'] = plugins or None
    document = config.get('live_rules_effective')
    if document is not None:
        from sc2shop.native.live_rules import digest
        document = deepcopy(document)
        from sc2shop.native.card_bans import REMOVED_CARDS
        document['pool_copies'] = {str(index): 0 for index in REMOVED_CARDS}
        if document.get('round_score_weights') is not None:
            config['round_score_weights'] = list(document['round_score_weights'])
        document['revision'] = digest({k:v for k,v in document.items() if k != 'revision'})
        config['live_rules_effective'] = document
    return config
