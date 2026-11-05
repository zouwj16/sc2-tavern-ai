"""Environment protocol shared by teachers, checkpoints and GPU training.

``DEFAULTS`` lists every configuration key with the value a missing key means;
``env_config`` extracts the environment protocol of a config; ``code_hash``
fingerprints the Python/native rule implementation recorded in checkpoints.
"""
import hashlib
from pathlib import Path

from .algorithms import comparison, ppo_controls
from .backends import backend_name
from .evaluation_sampling import DEFAULT_BUDGET
from ..native.race_power import DEFAULT_COEFFICIENTS, normalize


DEFAULTS = dict(envs=1, rollout=128, updates=100, epochs=4, minibatch=128,
                width=128, layers=2, lr=3e-4, entropy=.02, gae_lambda=.95,
                clip=.2, target_kl=.03, seed=17, device='cuda', threads=2,
                save_every=5, eval_every=10, eval_episodes=DEFAULT_BUDGET, hours=0.,
                shaping=True, weights=[1.] * 9, scale=10000., packs=None,
                attribute_upgrades=None, max_steps=10000, turn_action_limit=200,
                auxiliary_target_mask=True, serial=False, async_sampling=False,
                eval_full_every=0, eval_full_episodes=DEFAULT_BUDGET, eval_initial=True,
                eval_baselines=True, tensorboard=True, workers=0,
                inference_batch=1, inference_wait_ms=0., worker_cpus=None, learner_cpus=None,
                inference_cache=True, bootstrap_cache=True, backend='native',
                deduplicate_training_sequences=False, cuda_graph_inference=False,
                prepack_training_batches=False, pipeline_batch_preparation=False,
                observation_encoding='structured-v2', value_coef=.5, max_grad_norm=.5,
                training_matmul_precision='highest', parameter_schedules=None, eval_on_continuation=False)

DEFAULTS.update({'freeze_end_turn': False, 'action_hygiene': True, 'early_score_weight': 0.0, 'round_score_weights': [0.2857142857142857, 0.272108843537415, 0.2585034013605442, 0.24489795918367346, 0.23129251700680273, 0.21768707482993196, 0.20408163265306123, 0.19047619047619047, 0.17687074829931973, 0.16326530612244897, 0.14965986394557823, 0.1360544217687075, 0.16326530612244897, 0.12396069538926681, 0.12396069538926681, 0.12396069538926681], 'protoss_t6_entry_bonus': 0.0, 'early_tavern_bonuses': [0.25, 0.25, 0.25], 'early_tavern_full_rounds': [6, 10, 12], 'early_tavern_fade_rounds': 4, 'freeze_purchase_commitment': True, 'power_scoring_v7': True, 'power_auras_v8': True})


DEFAULTS.update(ppo_controls.DEFAULTS)
DEFAULTS.update(comparison.DEFAULTS)
DEFAULTS.update(evaluation_learner_cpus=None,evaluation_worker_cpus=None)
# Execution only: >1 overlaps rollout inference with environment steps.
DEFAULTS.update(sampling_groups=1)
# Run-directory storage budget and history retention.
DEFAULTS.update(storage_budget_bytes=0, storage_reserve_bytes=100_000_000, storage_budget_root='',
                history_interval_seconds=0, history_max_count=24, compact_training_logs=False,
                cleanup_evaluation_checkpoints=False, keep_initial_checkpoint=False)
# Optional, off by default: absent from older checkpoints means the joint entropy.
DEFAULTS.update(hierarchical_entropy=False)
DEFAULTS.update(hero="", hero_pool=None, hero_combat_horizon=30.)
DEFAULTS.update(banned_cards=None, pretrained_init=None, interventions=None)
# Hardware-independent budget: stop once the run's step counter reaches this many
# environment steps (0 = no budget). Hot-updatable like ``updates``.
DEFAULTS.update(env_steps=0)
DEFAULTS.update(race_power_coefficients=dict(DEFAULT_COEFFICIENTS))
DEFAULTS.update(value_channels=1, reward_components=None, value_scales=None,
                objective_weights=None, balance_control=None, training_seed_mapping='virtual')
DEFAULTS.update(unit_embedding_rank=None, hero_readout=False)


DEFAULTS.update(live_rules_file=None, live_rules_effective=None)

def env_config(c):
    if c.get('interventions') and backend_name(c) != 'native':
        raise ValueError('Interventions require native backend')
    result = {k: c[k] for k in ('shaping', 'weights', 'scale', 'packs', 'attribute_upgrades', 'max_steps')}
    result['bootstrap_cache'] = c.get('bootstrap_cache',True)
    result['backend'] = backend_name(c)
    if result['backend'] == 'native':
        # Missing keys in a historical checkpoint mean the OLD protocol.
        result['turn_action_limit'] = c.get('turn_action_limit', 0)
        result['auxiliary_target_mask'] = c.get('auxiliary_target_mask', False)
        result['observation_encoding'] = c.get('observation_encoding', 'text-v6')
        result['banned_cards'] = c.get('banned_cards')
        result['interventions'] = c.get('interventions')
        result['live_rules_enabled'] = bool(c.get('live_rules_file'))
        result['live_rules_effective'] = c.get('live_rules_effective')
        result['race_power_coefficients'] = normalize(c.get('race_power_coefficients'))
        result['action_hygiene'] = c.get('action_hygiene', False)
        result['freeze_end_turn'] = c.get('freeze_end_turn', False)
        result['early_score_weight'] = c.get('early_score_weight', 0.)
        result['round_score_weights'] = c.get('round_score_weights')
        result['protoss_t6_entry_bonus'] = c.get('protoss_t6_entry_bonus', 0.)
        result['early_tavern_bonuses'] = c.get('early_tavern_bonuses')
        result['early_tavern_full_rounds'] = c.get('early_tavern_full_rounds')
        result['early_tavern_fade_rounds'] = c.get('early_tavern_fade_rounds', 4)
        result['freeze_purchase_commitment'] = c.get('freeze_purchase_commitment', False)
        result['power_scoring_v7'] = c.get('power_scoring_v7', False)
        result['power_auras_v8'] = c.get('power_auras_v8', False)
        result['reward_components'] = c.get('reward_components')
        result['training_seed_mapping'] = c.get('training_seed_mapping', 'virtual')
    for key, default in (('hero', ''), ('hero_pool', None), ('hero_combat_horizon', 30.)):
        result[key] = c.get(key, default)
    if result['hero'] or result['hero_pool']:
        from ..native.heroes import supported_names
        names = supported_names(result)
        if not result['hero']:
            result['hero_pool'] = list(names)
    return result


def code_hash():
    root = Path(__file__).resolve().parents[1]
    from ..native.compiled_backend import verify_native_backend
    verify_native_backend(root)
    h = hashlib.sha256()
    for p in implementation_files(root):
        h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def implementation_files(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return (sorted(root.glob('*.py')) + sorted((root/'rl').rglob('*.py'))
            + [root/'rounds.py'] + sorted((root/'native').rglob('*.py')) + sorted((root/'native/data').glob('*.json'))
            + sorted((root/'native').glob('*.so')) + sorted((root/'native').glob('*.pyd')))
