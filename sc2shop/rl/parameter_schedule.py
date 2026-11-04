"""Learner-boundary wall-clock schedules; checkpointed origin never restarts."""
import copy
import math


def normalize(value):
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {'lr', 'entropy'}:
        raise ValueError('Schedules support lr and entropy only')
    result = copy.deepcopy(value)
    for key, spec in result.items():
        if not isinstance(spec, dict) or set(spec)-{'curve'} != {'initial', 'final', 'seconds'}:
            raise ValueError('Schedule requires initial, final, seconds')
        if any(type(spec[k]) not in (int, float) or not math.isfinite(spec[k]) for k in ('initial','final','seconds')):
            raise ValueError('Schedule values must be finite numbers')
        if spec['seconds'] <= 0 or not 0 <= spec['final'] <= spec['initial'] <= 1:
            raise ValueError('Invalid decreasing schedule')
        if key == 'lr' and spec['final'] <= 0:
            raise ValueError('Learning rate must remain positive')
        if spec.get('curve','linear') not in ('linear','exponential'):
            raise ValueError('Unknown schedule curve')
        if spec.get('curve')=='exponential' and spec['final']<=0:
            raise ValueError('Exponential schedule endpoints must be positive')
    return result


def value_at(spec, started, now):
    progress=min(1.,max(0.,(now-started)/spec['seconds']))
    if progress==0.:return spec['initial']
    if progress==1.:return spec['final']
    if spec.get('curve','linear')=='exponential':
        return spec['initial']*math.exp(math.log(spec['final']/spec['initial'])*progress)
    return spec['initial']+(spec['final']-spec['initial'])*progress


class ParameterSchedule:
    def __init__(self, config, started, saved=None):
        self.spec = normalize(config.get('parameter_schedules'))
        if saved and self.spec != saved['spec']:
            raise ValueError('Checkpoint schedule differs from runtime')
        self.started = saved['started'] if saved else started
        self.values = dict(saved.get('values', {})) if saved else {}
        if not isinstance(self.started, (int, float)) or not math.isfinite(self.started):
            raise ValueError('Invalid schedule origin')

    def apply(self, config, optimizer, now, overrides):
        self.values = {}
        for key, spec in self.spec.items():
            if key in overrides:
                continue  # an explicit hot scalar takes precedence
            value = value_at(spec,self.started,now)
            config[key] = self.values[key] = value
        for group in optimizer.param_groups:
            group['lr'] = config['lr']

    def state(self):
        return dict(spec=copy.deepcopy(self.spec), started=self.started, values=dict(self.values))
