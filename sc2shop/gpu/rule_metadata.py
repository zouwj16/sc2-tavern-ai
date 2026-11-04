"""Expose the fixed scoring inputs consumed by the CUDA environment."""


def snapshot(profile, rules):
    from sc2shop.native.hyperion_diminishing import FULL_COUNT
    from sc2shop.native.map_ai13 import VERSION, MAP_SHA256
    live=profile['live_rules_effective']
    prices=dict(rules.reward_unit_values);prices.update(live.get('reward_values') or {})
    changed={name:value for name,value in prices.items()
             if value!=rules.economic_unit_values[name] or name in (live.get('reward_values') or {})}
    return dict(backend='cuda',map_version=VERSION,map_raw_sha256=MAP_SHA256,adun_offer_rows=5,unit_reward_values=changed,
                hyperion_diminishing=dict(unit='SJHyperion',full_count=live.get('reward_parameters',{}).get('hyperion_full_count',FULL_COUNT),excess_coefficient=.5,scope='army'),
                queen_bonus_scope='first-real-queen-in-board-order',
                pool_names={str(k):rules.templates[int(k)].name for k in live.get('pool_copies',{})},
                reward_parameters=dict(live.get('reward_parameters') or {}),
                round_score_weights=profile['round_score_weights'],
                pool_copies=dict(live.get('pool_copies') or {}),
                buff_coefficients=dict(live.get('buff_coefficients') or {}),
                card_race_multipliers=dict(live.get('card_race_multipliers') or {}),
                card_multipliers=dict(live.get('card_multipliers') or {}),
                freeze_end_turn=profile['freeze_end_turn'])
