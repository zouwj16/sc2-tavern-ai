from sc2shop.native.rules import load_rules
from sc2shop.native.pool import CardPool
from sc2shop.rl.evaluation_pool import formal_pool
from sc2shop.rl.backends import make_environment
from sc2shop.rl.config import DEFAULTS, env_config
from sc2shop.gpu.tables import compile_tables


def test_removed_card_cannot_reenter_training_or_formal_pool():
    rules=load_rules()
    for config in (dict(DEFAULTS, backend='native', packs=list(range(1,13))),
                   formal_pool(dict(DEFAULTS, backend='native', packs=list(range(1,13))))):
        env=make_environment(env_config(config));env.reset(19)
        assert 128 in env.banned_cards and env.pool.remaining[128]==0
    pool=CardPool(rules,range(1,13),pool_copies={128:99})
    pool.return_card(128)
    assert pool.remaining[128]==0


def test_gpu_default_and_formal_quantity_agree():
    table=compile_tables()
    assert table.arrays['templates'][128,9]==0
    assert formal_pool({})['live_rules_effective']['pool_copies']['128']==0
