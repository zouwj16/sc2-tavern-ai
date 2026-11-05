"""One measured teacher denominator for a distillation run's entire history."""
from collections import Counter
import hashlib
import json
import math
import struct
from pathlib import Path

from sc2shop.rl.monitoring import atomic_json


def summary(result):
    episodes = result['episodes']
    return dict(objective=math.fsum(e['objective'] for e in episodes)/len(episodes),
                final_power=math.fsum(e['rounds'].get(16, e['rounds'].get('16', e['rounds'].get(15, e['rounds'].get('15'))))
                                      for e in episodes)/len(episodes))


def identity(teachers, scales):
    scales = [struct.unpack('f', struct.pack('f', value))[0] for value in scales]
    return hashlib.sha256(json.dumps(dict(teachers=teachers, scales=scales),
                                   sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def pin(folder, teacher_folder, teachers, scales, heroes):
    """Pin the original full teacher measurement; never choose a later high score."""
    folder, teacher_folder = Path(folder), Path(teacher_folder)
    path = folder/'teacher-baseline-reference.json'
    expected = identity(teachers, scales)
    source = teacher_folder/'eval_results/full_u0000000.json'
    payload = source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        reference = json.loads(path.read_text('utf8'))
        if reference.get('protocol') != 'fixed-teacher-baseline-v1' or reference.get('teacher_identity') != expected:
            raise ValueError('Fixed teacher identity differs from this run')
        if reference['source_sha256'] != digest:
            raise ValueError('Pinned teacher evaluation changed')
        return reference
    result = json.loads(payload)
    if (result.get('status'), result.get('policy'), result.get('card_pool')) != ('complete', 'argmax', 'formal'):
        raise ValueError('Teacher baseline must be complete argmax with the formal pool')
    counts = Counter(e['hero'] for e in result['episodes'])
    if counts != Counter({hero: 64 for hero in heroes}):
        raise ValueError('Teacher baseline requires exactly 64 measured games for every hero')
    values = summary(result)
    if not all(math.isfinite(v) and v > 0 for v in values.values()):
        raise ValueError('Teacher baseline denominators must be positive and finite')
    reference = dict(protocol='fixed-teacher-baseline-v1', policy='argmax', card_pool='formal',
                     **values, cases=len(result['episodes']), per_hero=64, run=teacher_folder.name,
                     source_result=str(source), source_sha256=digest,
                     suite_id=result['suite_id'], teacher_identity=expected,
                     hero_counts=dict(counts), measured_at=result.get('completed_at'))
    atomic_json(path, reference)
    return reference


def comparison(student, reference, episodes):
    teacher = {key: reference[key] for key in ('objective', 'final_power')}
    return dict(results=dict(teacher=teacher, student=student),
                ratios={key: student[key]/teacher[key] for key in teacher}, episodes=episodes,
                teacher_baseline=dict(protocol=reference['protocol'], source_sha256=reference['source_sha256'],
                                      cases=reference['cases'], run=reference['run']))
