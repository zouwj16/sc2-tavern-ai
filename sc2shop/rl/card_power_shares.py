"""Read-only card-name attribution; normalize and display usable records."""
from collections import defaultdict
from math import fsum, isfinite

PROTOCOL='final-card-name-shares-v2'
RACE_PROTOCOL='final-card-race-shares-v1'
# Card race codes: 0 terran, 1 zerg, 2 protoss, 3 neutral.  The bar order is
# protoss, zerg, terran, neutral (same order as the unit-race dashboard bar).
RACE_ORDER=(2,1,0,3)

def measure(env, power):
    # Intercept the actual scorer, including its global auras/melee context.
    # Do not remove cards to estimate marginal power: that changes their auras.
    original=env.card_power;parts=defaultdict(list);depth=0;race_parts=[0.,0.,0.,0.]
    def record(card, sacrifice=0):
        nonlocal depth
        depth+=1
        try: value=original(card,sacrifice)
        finally: depth-=1
        if depth==0:
            # Gold is a separate flag. Use the live display name so transformed
            # cards (e.g. Queen of Blades) are not mislabeled as their template.
            name=card.name
            if name and isfinite(value) and value>=0:
                parts[name].append(value)
                race=getattr(card,'race',None)
                if race in RACE_ORDER:race_parts[RACE_ORDER.index(race)]+=value
        return value
    env.card_power=record
    # Match RoundMeasurements.final, including permanent live overrides while
    # excluding temporary exploration values and race reward coefficients.
    values=getattr(env,'public_unit_values',None)
    if values is None:values=env.power_unit_values
    try:total=power(unit_values=values)
    finally:env.card_power=original
    values={name:fsum(rows) for name,rows in parts.items()}
    attributed=fsum(values.values())
    if not isfinite(total) or total<0:total=attributed
    race_total=fsum(race_parts)
    return dict(protocol=PROTOCOL,total=total,powers=values,
                shares={name:value/attributed for name,value in values.items()} if attributed>0 else None,
                race_protocol=RACE_PROTOCOL,
                race_shares=[value/race_total for value in race_parts] if race_total>0 else None)

def usable_parts(values):
    if not isinstance(values,dict):return {}
    return {name:value for name,value in values.items() if isinstance(name,str) and name
            and isinstance(value,(int,float)) and not isinstance(value,bool) and isfinite(value) and value>=0}

def statistics(evaluation):
    if evaluation.get('status')!='complete' or not evaluation.get('episodes'):return {}
    episodes=evaluation['episodes'];sums=defaultdict(list);valid=zero=0
    for episode in episodes:
        record=episode.get('final_card_power') or {}
        if not isinstance(record,dict):continue
        parts=usable_parts(record.get('powers')) or usable_parts(record.get('shares'))
        total=fsum(parts.values())
        if total<=0:
            if parts or record.get('total')==0:zero+=1
            continue
        valid+=1
        for name,value in parts.items():sums[name].append(value/total)
    if not valid:return {}
    return dict(protocol=PROTOCOL,n=len(episodes),valid_episodes=valid,zero_power_episodes=zero,
                shares={name:fsum(values)/valid for name,values in sums.items()})
