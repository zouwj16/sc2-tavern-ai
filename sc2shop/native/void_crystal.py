"""Unit-weighted reward for upgrade definition 18; no combat simulation."""
UPGRADE = 18
PROTOCOL = 'void-crystal-unit-weighted-v1'
DEFAULT = .1
COEFFICIENTS = {'Tempest':.3,'Tempest2':.3,'TempestPurifier':.3,
                'VoidRay':0.,'VoidRayShakuras':0.,'VoidRayTaldarim':0.}
INEFFECTIVE = frozenset(k for k,v in COEFFICIENTS.items() if v==0.)


def parameters(stats):return stats.buff_coefficients.get(str(UPGRADE),(DEFAULT,COEFFICIENTS))


def bonus(stats, sacrifice=0):
    env=stats.env
    count=stats.upgrade_counts.get(UPGRADE,0) if UPGRADE in env.attribute_upgrades else 0
    if not count:return 0.
    if env.rules.upgrades[str(UPGRADE)]['lv_不可叠加']:count=1
    from .buff_rewards import weighted
    default,units=parameters(stats)
    return count*weighted(stats,default,units,sacrifice)
