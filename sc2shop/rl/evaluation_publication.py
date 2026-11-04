"""One durable evaluation record and merge rule for every dashboard producer."""
from pathlib import Path
import json


def merge_evaluation(previous, incoming):
    if not previous:return dict(incoming)
    if previous.get('status')=='complete':
        if incoming.get('status')!='complete':return dict(previous)
        if any(previous.get(k)!=incoming.get(k) for k in ('suite_id','steps')):
            return dict(previous)
    result=dict(previous)
    result.update({key:value for key,value in incoming.items()
                   if key == 'missing_metrics' or key not in previous or value not in (None,{},[])})
    return result


def result_path(run,suite,update):
    if suite not in ('full','quick') or type(update) is not int or update<0:
        raise ValueError('Invalid evaluation identity')
    return Path(run)/'eval_results'/f'{suite}_u{update:07d}.json'


def publish_evaluation(run,result):
    from sc2shop.rl.monitoring import atomic_json
    path=result_path(run,result['suite'],result['update'])
    previous=json.loads(path.read_text('utf8')) if path.exists() else {}
    if previous and any(previous.get(k)!=result.get(k) for k in ('suite_id','steps')):
        raise ValueError('Cannot overwrite an evaluation with different cases or progress')
    value=merge_evaluation(previous,result)
    if value!=previous:atomic_json(path,value)
    return path


def initialize_run(run,config,manifest,*,schema=None,launch=None,protocol=None):
    from sc2shop.rl.monitoring import atomic_json
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/'config.json',config)
    atomic_json(run/'manifest.json',manifest)
    if schema is not None:atomic_json(run/'schema.json',schema)
    if launch is not None:
        launch=dict(launch)
        if protocol is not None:
            path=run/'runtime-preflight.json'
            atomic_json(path,dict(passed=True,code_hash=manifest['code_hash'],protocol=protocol))
            launch['runtime_preflight']=str(path.resolve())
        atomic_json(run/'launch.json',launch)
