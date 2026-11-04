"""Bound detailed evaluation storage while preserving every chart point."""
import json
from pathlib import Path
from sc2shop.rl.monitoring import atomic_json


def compact_history(run, keep=10):
    run = Path(run)
    index = run/'evaluation_retention.json'
    cursor = json.loads(index.read_text('utf8'))['compacted_through'] if index.exists() else -1
    files = sorted((run/'eval_results').glob('full_u*.json'))
    for path in files[:-keep]:
        update = int(path.stem.split('_u')[1])
        if update <= cursor:continue
        record = json.loads(path.read_text('utf8'))
        if not record.get('publication', {}).get('complete'):continue
        episodes = record.pop('episodes', [])
        record['cases'] = [{key:row[key] for key in ('seed', 'hero', 'packs')} for row in episodes]
        record['episode_details_retained'] = False
        atomic_json(path, record)
        cursor = update
    atomic_json(index, dict(detailed_evaluations=keep, compacted_through=cursor,
                           policy='Keep all summaries and cases; retain the latest detailed evaluations.'))
