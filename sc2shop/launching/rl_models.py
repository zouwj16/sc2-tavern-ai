"""Resolve a supplied RL model batch into an immutable merged-distillation recipe."""
from copy import deepcopy
import hashlib
from pathlib import Path

BASE = ('T', 'P', 'Z', 'N')
SPECIALISTS = {'swann': '斯旺', 'evolution': '进化腔', 'mengsk': '蒙斯克',
               'tychus': '泰凯斯', 'mothership-core': '母舰核心',
               'reaper': '收割者', 'infestor': '感染虫', 'kerrigan': '凯瑞甘',
               'archon': '执政官', 'medic': '医疗兵',
               'overlord': '王虫', 'disruptor': '干扰者'}


def parse_models(values):
    result = {}
    for value in values:
        role, separator, source = value.partition('=')
        role = role.upper() if role.upper() in BASE else role.lower()
        if not separator or not source or role not in (*BASE, *SPECIALISTS):
            raise ValueError('Use ROLE=run-or-checkpoint; roles: '+ ' '.join((*BASE, *SPECIALISTS)))
        if role in result: raise ValueError('Duplicate RL model role: '+role)
        result[role] = source
    missing = set(BASE)-result.keys()
    if missing: raise ValueError('Missing base RL models: '+', '.join(sorted(missing)))
    return result


def checkpoint_path(source, root, storage):
    """A bare run name means its best, never last/final or an unrelated latest run."""
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = Path(root)/(Path(storage)/path if len(path.parts)==1 and path.suffix!='.pt' else path)
    if path.is_dir(): path = path/'best.pt'
    if not path.is_file(): raise ValueError('RL checkpoint not found (run directories require best.pt): '+str(path))
    return path.resolve()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''): digest.update(block)
    return digest.hexdigest()


def freeze_weights(source, target, expected_hash=None):
    """Do not copy PPO worlds/Adam into the teacher bank or its GPU loads."""
    import torch
    before = source.stat()
    state = torch.load(source, map_location='cpu', weights_only=False, mmap=True)
    if (not isinstance(state, dict) or not isinstance(state.get('model'), dict)
            or not state['model'] or not state.get('architecture', {}).get('kind', '').startswith('gpu-')):
        raise ValueError('Expected a CUDA/JAX RL checkpoint with model and architecture: '+str(source))
    source_hash = file_hash(source)
    after = source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns)!=(after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Checkpoint changed while selecting it: '+str(source))
    if expected_hash and expected_hash!=source_hash:
        raise ValueError('Default model checksum differs: '+str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=state['model'], architecture=state['architecture']), target)
    return dict(source=str(source), source_sha256=source_hash,
                checkpoint=str(target), sha256=file_hash(target),
                update=state.get('update', state.get('updates')), architecture=state['architecture'])


def configure(template, runtime, request):
    """One-time import boundary; the sealed job thereafter uses only snapshots."""
    from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
    from .gpu import write
    config = deepcopy(template)
    sources = request['rl_models']
    defaults = {t.get('hero'): t for t in config.get('teachers', []) if t.get('hero')}
    runtime = Path(runtime).resolve()
    records = {}; teachers = []
    roles=BASE if request.get('base_only') else (*BASE,*SPECIALISTS)
    for role in roles:
        hero = SPECIALISTS.get(role, '')
        default = defaults.get(hero)
        source = sources.get(role)
        if source is None:
            if default is None:
                if config.get('required_specialists'):
                    raise ValueError('Missing registered specialist: '+role)
                continue
            source = default['checkpoint']
        path = checkpoint_path(source, request['root'], request['storage_root'])
        record = freeze_weights(path, runtime/'models'/f'{role}.pt',
                                default.get('sha256') if role not in sources else None)
        records[role] = record
        teachers.append(dict(name=role, hero=hero, checkpoint=record['checkpoint'], sha256=record['sha256']))
    source = request.get('student') or config['student']
    path = checkpoint_path(source, request['root'], request['storage_root'])
    records['student'] = freeze_weights(path, runtime/'models/student.pt',
        None if request.get('student') else config.get('student_sha256'))
    # Every new batch gets a new calibration and baseline. Never carry a
    # certificate, baseline, resume state or scales from unrelated teachers.
    for key in list(config):
        if key.startswith(('fixed_router', 'calibrated_router', 'teacher_baseline', 'continuation', 'resume_')):
            del config[key]
    specialists = len(teachers)-len(BASE)
    detail = f'{specialists} 专项 + 本批校准四族' if specialists else '四族老师'
    config.update(teachers=teachers, student=records['student']['checkpoint'],
                  student_sha256=records['student']['sha256'],
                  width=records['student']['architecture']['width'],
                  router_scales=[1.]*4, router_target=config.get('router_target',[.3,.3,.3,.1]),
                  evaluation_episodes=len(NAMES)*64,
                  display_detail='自然 FIFO · '+detail,
                  teacher_display_detail='蒸馏老师基线 · '+detail)
    write(runtime/'RL_MODELS.json', dict(format_version=1, models=records, hero_pool=list(NAMES),
          calibration='fresh four-base-only; all supported heroes', router_target=config['router_target'],
          evaluation_per_hero=64, training_hours=request['hours']))
    return config
