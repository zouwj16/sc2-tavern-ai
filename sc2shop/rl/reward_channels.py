"""Optional additive reward channels on the shared environment and snapshot path."""
from sc2shop.rounds import TRAINING_ROUNDS
import numpy as np

RACES = ('protoss', 'zerg', 'terran')


def shares(power):
    power = np.asarray(power, dtype=np.float64)
    if power.ndim != 1 or power.size not in (3, 4) or not np.isfinite(power).all() or (power < -1e-7).any():
        raise ValueError('Expected finite nonnegative race contributions')
    power = np.maximum(power, 0.)
    total = power.sum()
    return power / total if total > 1e-8 else None


class PowerParts:
    def __init__(self, env, use_effective=True):
        from ..native.race_power import unit_races
        races = unit_races()
        values = env.power_unit_values if use_effective else env.public_unit_values
        self.zero = {unit: 0. for unit in values}
        self.tables = [{unit: value if races[unit] == race else 0. for unit, value in values.items()}
                       for race in RACES]
        self.neutral = {unit: value if races[unit] == 'neutral' else 0. for unit, value in values.items()}
        self.other = {unit: value if races[unit] not in RACES else 0. for unit, value in values.items()}
        self.identity = values

    def measure(self, env, total=None):
        constant = float(env.power(unit_values=self.zero))
        components = np.array([float(env.power(unit_values=table))-constant for table in self.tables])
        neutral = max(0., float(env.power(unit_values=self.neutral))-constant)
        non_pzt = float(env.power(unit_values=self.other))
        total = float(env.power(unit_values=self.identity)) if total is None else float(total)
        if (not np.isfinite([*components, neutral, non_pzt, total, constant]).all()
                or not np.isclose(components.sum()+non_pzt, total, rtol=1e-8, atol=1e-5)):
            raise ValueError('Reward decomposition differs from the environment scorer')
        result = shares(components)
        unit_result = shares([*components, neutral])
        return dict(power=components.tolist(), neutral_power=neutral, non_pzt_power=non_pzt,
                    constant=constant, total=total,
                    shares=None if result is None else result.tolist(),
                    unit_shares=None if unit_result is None else unit_result.tolist(),
                    non_pzt_fraction=non_pzt/total if total > 0 else 0.)


class RewardChannels:
    """Capture additive race rewards at the existing round-score event.

    The game, observation and scalar objective remain owned by the inner
    environment. Active rule tables and weights refresh after its reset/restore.
    """
    protocol_id = 'weighted-round-power-prices-v1'

    def __init__(self, env, components):
        if components != ['quality', *RACES]: raise ValueError('Unsupported reward decomposition')
        self.env = env
        self.rounds = {}
        self._refresh()
        original = env._record_round_score
        def record():
            original()
            turn = env.state.round
            measured = self.parts.measure(env, total=env.state.round_scores[turn])
            self.rounds[turn] = measured
        env._record_round_score = record

    def __getattr__(self, name): return getattr(self.env, name)

    @property
    def unwrapped(self): return self.env

    def _refresh(self):
        self.parts = PowerParts(self.env)
        self.weights = np.asarray(self.env.round_score_weights, dtype=np.float64)
        if self.weights.shape != (TRAINING_ROUNDS,) or not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError('Invalid round reward weights')

    def reset(self, seed=0, options=None):
        result = self.env.reset(seed, options)
        self.rounds = {}
        self._refresh()
        return result

    def _step(self, action, *, compute_reward=True, score_cache=None):
        previous = set(self.rounds)
        obs, quality, done, truncated, info = self.env._step(
            action, compute_reward=compute_reward, score_cache=score_cache)
        fresh = [r for r in self.rounds if r not in previous]
        race_reward = sum((self.weights[r-1]*np.asarray(self.rounds[r]['power'])/self.env.scale
                           for r in fresh), np.zeros(3))
        reward = np.asarray([quality, *race_reward], dtype=np.float32) if compute_reward else None
        if done:
            measured = self.parts.measure(self.env)
            integrated = sum((self.weights[r-1]*np.asarray(v['power']) for r, v in self.rounds.items()), np.zeros(3))
            other = sum(self.weights[r-1]*v['non_pzt_power'] for r, v in self.rounds.items())
            if not np.isclose(integrated.sum()+other, self.env.power_objective(), rtol=1e-8, atol=1e-5):
                raise ValueError('Weighted reward channels differ from the training objective')
            allocation = shares(integrated)
            info = dict(info, shares=None if allocation is None else allocation.tolist(),
                        integrated_power=integrated.tolist(), integrated_non_pzt_power=other,
                        round_power=dict(self.rounds), round_score_weights=self.weights.tolist(),
                        composition_protocol=self.protocol_id, final_shares=measured['shares'],
                        final_power=measured['total'], final_base_power=float(self.env.base_power()),
                        power=measured['power'], non_pzt_power=measured['non_pzt_power'],
                        non_pzt_fraction=measured['non_pzt_fraction'])
        return obs, reward, done, truncated, info

    def step(self, action):
        action = int(action)
        if not 0 <= action < len(self.env.actions) or not self.env.observe()['mask'][action]:
            from ..native.state import InvalidAction
            raise InvalidAction('Illegal action')
        return self._step(self.env.actions[action])

    def replay_state(self):
        return dict(self.env.replay_state(), reward_channels=dict(protocol=self.protocol_id, rounds=dict(self.rounds)))

    def restore_replay(self, replay):
        channel = replay.get('reward_channels')
        if not channel or channel['protocol'] != self.protocol_id:
            raise ValueError('Missing reward channel history')
        obs = self.env.restore_replay({k: v for k, v in replay.items() if k != 'reward_channels'})
        self._refresh()
        self.rounds = {int(k): v for k, v in channel['rounds'].items()}
        if set(self.rounds) != set(self.env.state.round_scores): raise ValueError('Incomplete round channel history')
        return obs
