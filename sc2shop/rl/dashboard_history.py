"""Incremental, complete scalar history and audited training lineages.

Read-only telemetry: no model imports, checkpoint loads or training mutations.
"""
from sc2shop.rounds import final_round_value
import hashlib
from collections import OrderedDict
import json
import math
from pathlib import Path
import threading
import time
import zlib
import struct
from .. import runs
from .dashboard_rankings import hero_statistics, lineage_rankings, card_rankings, unified_evaluations, evaluation_views
from .card_power_shares import statistics as card_statistics
from .dashboard_modifications import describe as describe_modifications
from .evaluation_publication import merge_evaluation
from .dashboard_transport import METRIC_HISTORY, SUMMARY
from .evaluation_scope import read as read_scope, project as scoped_evaluation, identity as scope_identity


PROTOCOL = ('backend','weights','scale','shaping','packs','attribute_upgrades',
            'max_steps','turn_action_limit','auxiliary_target_mask','action_hygiene','early_score_weight','round_score_weights',
            'protoss_t6_entry_bonus','early_tavern_bonuses','early_tavern_full_rounds',
            'early_tavern_fade_rounds','freeze_purchase_commitment','power_scoring_v7','power_auras_v8','interventions')


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {} if default is None else default


def progress_origin(launch):
    return {key:launch.get('initial_'+key,0) or 0 for key in ('steps','update')} if launch.get('separate_curve') else dict(steps=0,update=0)


def relative_progress(row, origin):
    """Present this stage's progress without changing persisted training counters."""
    if not any(origin.values()):return row
    result=dict(row)
    for key in ('steps','update','last_eval_update'):
        if isinstance(row.get(key),(int,float)):
            result['total_'+key]=row[key]
            result[key]=row[key]-origin['steps' if key=='steps' else 'update']
    return result


def continuation_status(path):
    """A resumed process can report a heartbeat before its first update."""
    status = read_json(path/'status.json')
    distillation = read_json(path/'distillation-status.json')
    if distillation.get('training_kind') == 'supervised-distillation':
        if distillation.get('heartbeat',0) >= status.get('heartbeat',0):
            status = {**status, **distillation}
        elif status.get('training_kind') == 'supervised-distillation':
            # The trainer publishes faster than the read-only observer. Keep its
            # newer progress without dropping the observer's distillation schema.
            status = {**distillation, **status}
    launch = read_json(path/'launch.json')
    if launch.get('fresh_initialization') is False:
        for key in ('update', 'steps'):
            initial = launch.get('initial_'+key, 0)
            current = status.get(key, 0)
            if isinstance(initial, int) and initial >= 0 and isinstance(current, int):
                status[key] = max(initial, current)
    # Read the learner's applied receipt, never the pending control request.
    control = read_json(path/'training_control_status.json')
    parameters = control.get('parameters') or {}
    applied = {field:parameters[key] for key,field in (
        ('lr','learning_rate'), ('entropy','entropy_coefficient'),
        ('clip','clip_epsilon'), ('value_coef','value_coefficient'))
        if type(parameters.get(key)) in (int,float) and math.isfinite(parameters[key])}
    if applied:
        status['training_parameters'] = dict(applied, applied_at=control.get('applied_at'))
    return status


def audited_combo_replacement(migration, retained, evaluation):
    """An explicitly tested weight replacement retains progress, not old weights."""
    candidate=migration.get('candidate') or {}
    digest=candidate.get('candidate_sha256','')
    names=migration.get('reset_parameters') or []
    return bool(migration.get('passed') is True and migration.get('model_replacement_exact') is True
        and migration.get('optimizer_candidate_base_verified') is True
        and {'schema','spec','update','steps','python_rng','numpy_rng','torch_rng'}<=retained
        and migration.get('schema_hash')==migration.get('source_schema_hash')
        and migration.get('code_hash')==migration.get('source_code_hash')
        and len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
        and names and all(name.startswith(('action_head.','kind_head.')) for name in names)
        and evaluation.get('passed') is True and evaluation.get('candidate_sha256')==digest
        and (evaluation.get('parent') or {}).get('sha256')==candidate.get('parent_sha256'))


def audited_input_expansion(migration, retained, old, new, parameters):
    """Validate append-only input migrations by evidence, never by stage name."""
    allowed = {'hash','version','hero_features','hero_ids','structured_tokens','vocab_size',
               'card_features','card_scalars','shop_prices'}
    changed = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    if (not old or not new or not changed or changed - allowed
            or changed != set(migration.get('schema_changes', []))
            or not isinstance(old.get('version'), int) or not isinstance(new.get('version'), int)
            or new['version'] <= old['version']):
        return False
    for key in ('hero_features','card_features','card_scalars','structured_tokens'):
        before, after = old.get(key), new.get(key)
        if not isinstance(before, list) or not isinstance(after, list) or after[:len(before)] != before:
            return False
    old_ids, new_ids = old.get('hero_ids'), new.get('hero_ids')
    if (not isinstance(old_ids, dict) or not old_ids or not isinstance(new_ids, dict)
            or any(new_ids.get(k) != v for k,v in old_ids.items())
            or len(set(new_ids.values())) != len(new_ids)):
        return False
    if (not isinstance(old.get('vocab_size'), int) or not isinstance(new.get('vocab_size'), int)
            or new['vocab_size']-old['vocab_size'] != len(new['structured_tokens'])-len(old['structured_tokens'])):
        return False
    spec_kept = 'spec' in retained and old['card_features'] == new['card_features']
    if not spec_kept:
        specs = migration.get('spec_migration', {})
        before, after = specs.get('before', {}), specs.get('after', {})
        spec_kept = (before.get('card_dim') == len(old['card_features'])
                     and after == dict(before, card_dim=len(new['card_features'])))
    return (migration.get('passed') is True and spec_kept
            and migration.get('old_coordinates_preserved') is True
            and migration.get('new_weight_and_adam_coordinates_zero') is True
            and {'update','steps','python_rng','numpy_rng','torch_rng'} <= retained
            and migration.get('equivalence',{}).get('states',0) >= len(old_ids)
            and migration.get('equivalence',{}).get('max_probability_error') == 0
            and migration.get('equivalence',{}).get('max_value_error') == 0
            and migration.get('parameters') == parameters
            and migration.get('source_schema_hash') == old.get('hash')
            and migration.get('schema_hash') == new.get('hash'))


def audited_input_semantics(migration, retained, old, new, parameters):
    """A same-coordinate input change needs explicit semantic and state audits."""
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    allowed = {'hash', 'version', 'card_power_observation', 'army_power_observation'}
    return bool(old and new and changed == allowed
        and old.get('version') == 11 and new.get('version') == 13
        and new.get('card_power_observation') == new.get('army_power_observation') == 'raw-unit-base-power-v1'
        and changed == set(migration.get('schema_changes', []))
        and migration.get('observation_semantics_changed') is True
        and migration.get('passed') is True
        and migration.get('model_restore_exact') is True
        and migration.get('optimizer_restore_exact') is True
        and migration.get('reward_and_gameplay_unchanged') is True
        and migration.get('schema_hash') == new.get('hash')
        and migration.get('source_schema_hash') == old.get('hash')
        and migration.get('parameters') == migration.get('old_parameters') == parameters
        and isinstance(parameters, int) and parameters > 0
        and {'model','optimizer','spec','update','steps','python_rng','numpy_rng','torch_rng'} <= retained)


def compact_metric(row, backend=None, distillation_config=None):
    merged = bool(distillation_config and distillation_config.get('teacher_run_name'))
    if backend=='cuda-jax' and distillation_config:
        row=dict(row)
        row.setdefault('learning_rate',distillation_config['learning_rate'])
        row.setdefault('global_batch',distillation_config['minibatch'])
        if row.get('learning_seconds',0)>0 and 'optimizer_samples_per_second' not in row:
            samples=row.get('optimizer_samples')
            if samples is None and 'updates_per_cycle' in distillation_config:
                samples=distillation_config['updates_per_cycle']*distillation_config['minibatch']
            if samples is not None:row['optimizer_samples_per_second']=samples/row['learning_seconds']
    # Older GPU runs recorded soft cross entropy, without the batch's teacher
    # entropy. Those numbers cannot be reconstructed as KL from a checkpoint.
    if merged and 'supervised_loss' in row:
        row=dict(row, distillation_loss_protocol='kl-hard-ce-value-v1')
    if (backend=='cuda-jax' and not merged and 'supervised_loss' in row
            and row.get('distillation_loss_protocol') not in ('kl75-hard-ce25-v1','kl-hard-ce-v2')):
        row=dict(row)
        row['legacy_soft_ce_loss']=row.pop('supervised_loss')
        row['distillation_loss_protocol']='soft-ce75-hard-ce25-v1'
    return {key:value for key,value in row.items() if key!='episodes'
            and (not isinstance(value,(float,int)) or math.isfinite(value))}


def evaluation_coverage(rows):
    """Expose saved coverage so publication checks cannot mistake a linked name for visible history."""
    result={}
    for suite in ('full','quick'):
        complete=[r for r in rows if r.get('suite')==suite and r.get('status')=='complete']
        steps=[r['steps'] for r in complete if isinstance(r.get('steps'),(int,float))]
        result[suite]=dict(completed=len(complete),first_step=min(steps) if steps else None,
            last_step=max(steps) if steps else None,
            legacy=sum(r.get('power_metrics_protocol') not in ('raw-and-final-neutral-v1','raw-with-sacrifice-and-final-neutral-v2') for r in complete))
    return result


def audited_implementation_chain(path, launch, source_hash, current_hash, source_update):
    """Follow declared, state-preserving same-directory implementation audits."""
    if not source_hash or not current_hash:
        return False
    if source_hash == current_hash:
        return True
    if not isinstance(source_update, int):
        return False
    required = {'config', 'schema', 'spec', 'model', 'optimizer', 'workers', 'update', 'steps'}
    audits = []
    for key, name in launch.items():
        if not key.endswith('_migration') or not isinstance(name, str):
            continue
        candidate = (path/name).resolve()
        if candidate.parent != path.resolve() or candidate.suffix != '.json':
            continue
        audit = read_json(candidate)
        if (audit.get('passed') is True and required <= set(audit.get('preserved', []))
                and isinstance(audit.get('source_update'), int)
                and audit.get('source_code_hash') and audit.get('code_hash')):
            audits.append(audit)
    pending = [(source_hash, source_update)]; visited = set()
    while pending:
        fingerprint, update = pending.pop()
        if (fingerprint, update) in visited:
            continue
        visited.add((fingerprint, update))
        for audit in audits:
            if audit['source_code_hash'] != fingerprint or audit['source_update'] < update:
                continue
            if audit['code_hash'] == current_hash:
                return True
            pending.append((audit['code_hash'], audit['source_update']))
    return False


def compact_evaluation(row, run=None):
    if run is not None:
        config=read_json(run/'gpu_config.json')
        if config.get('teacher_run_name') and row.get('suite')=='full' and row.get('status')=='complete':
            summary=read_json(run/('initial-0.json' if row.get('update')==0 else f"development-{row.get('update')}.json"))
            if summary.get('results') and summary.get('ratios'):
                row=dict(row,distillation_retention=summary['ratios'],
                         distillation_comparison=dict(summary,teacher_run=config['teacher_run_name']))
        from .net_objective import chart_summary
        row=chart_summary(row,read_json(run/'config.json'),run/'net-objective-summaries')
    if row.get('evaluation_backend')=='cuda' and 'distillation_retention' not in row and 'retention' in row:
        row=dict(row,distillation_retention=row['retention'])
    if 'hero_objective_statistics' not in row and row.get('episodes'):
        row=dict(row,hero_objective_statistics=hero_statistics(row,'objective'))
    if not row.get('card_power_statistics') and row.get('episodes'):
        row=dict(row,card_power_statistics=card_statistics(row))
    if 'hero_power_statistics' not in row and row.get('episodes'):
        row = dict(row, hero_power_statistics=hero_statistics(row))
    # Never turn a failed/incomplete evaluation into a score of zero.
    if 'late_statistics' not in row and row.get('status') == 'complete' and row.get('episodes'):
        from .evaluation import statistics
        values = [e.get('late_objective') for e in row['episodes']]
        if all(isinstance(v, (int, float)) for v in values):
            row = dict(row, late_statistics=statistics(values))
    if 'early_statistics' not in row and row.get('episodes'):
        from .evaluation_metrics import aggregate
        row = dict(row, **aggregate(row['episodes']))
    if 'round_power_statistics' not in row and row.get('episodes'):
        from .evaluation_metrics import round_power_statistics
        measured = round_power_statistics(row['episodes'])
        if measured: row = dict(row, round_power_statistics=measured)
    if 'final_unit_count_statistics' not in row and row.get('episodes'):
        from .evaluation_metrics import unit_count_statistics
        measured = unit_count_statistics(row['episodes'])
        if measured: row = dict(row, final_unit_count_statistics=measured)
    if 'unit_composition_statistics' not in row and row.get('episodes'):
        from .unit_composition import statistics as composition_statistics
        measured = composition_statistics(row['episodes'])
        if measured: row = dict(row, unit_composition_statistics=measured)
    return {key:value for key,value in row.items() if key!='episodes'}


class CachedRecord:
    """Small chart view plus losslessly compressed research fields."""
    __slots__ = ('summary', 'details', 'digest')

    def __init__(self, row, metric=False, reuse=()):
        self.digest=hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).digest()
        keys = (*METRIC_HISTORY, 'seconds') if metric else (
            'update', 'steps', 'suite', 'suite_id', 'status', 'source_run', 'power_metrics_protocol',
            'hero_power_statistics', 'hero_objective_statistics', 'card_power_statistics', 'unit_composition_statistics', 'hero_race_statistics',
            'distillation_retention', 'distillation_comparison', 'training_kind', 'policy', 'evaluation_role', *SUMMARY)
        self.summary = {key:row[key] for key in keys if key in row}
        details = {key:value for key,value in row.items() if key not in self.summary}
        if not metric:
            for key in ('base_rounds', 'rounds', 'round_power_statistics'):
                if key in row:
                    self.summary[key] = {r:value for r,value in row[key].items() if str(r) in ('10','15','16')}
                    details[key] = row[key]
        self.details = zlib.compress(json.dumps(details, ensure_ascii=False, separators=(',',':')).encode(), 1) if details else b''
        for previous in reuse:
            for key,value in self.summary.items():
                if key in previous.summary and value == previous.summary[key]:
                    self.summary[key] = previous.summary[key]
            if self.details == previous.details: self.details = previous.details

    def get(self, key, default=None): return self.summary.get(key, default)
    def __getitem__(self, key): return self.summary[key]

    def fingerprint(self, member, full, hours=None, origin=(0,0)):
        clock=b'none' if hours is None else struct.pack('<d',hours)
        return hashlib.sha256(self.digest+member.encode()+b'\0'+bytes([full])+clock+struct.pack('<qq',*origin)).digest()

    def view(self, full=False):
        result = dict(self.summary)
        if full and self.details: result.update(json.loads(zlib.decompress(self.details)))
        return result


class JsonlHistory:
    def __init__(self, path, compact, key):
        self.path, self.compact, self.key = path, compact, key
        self.offset, self.identity, self.modified = 0, None, None
        self.rows, self.invalid_lines = {}, 0

    def read(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self.rows = {}; self.offset = 0; self.identity = None
            return []
        identity = (stat.st_dev, stat.st_ino)
        if (identity != self.identity or stat.st_size < self.offset
                or (stat.st_size == self.offset and self.modified != stat.st_mtime_ns)):
            self.rows = {}; self.offset = 0; self.invalid_lines = 0
        self.identity = identity
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line or not line.endswith(b'\n'):
                    break  # Keep the incomplete tail for the next refresh.
                self.offset = stream.tell()
                try:
                    raw = json.loads(line)
                    if not isinstance(raw,dict):raise ValueError('not an object')
                    row = self.compact(raw)
                    self.rows[self.key(row)] = row
                except (ValueError,KeyError,TypeError):
                    self.invalid_lines += 1
        self.modified = stat.st_mtime_ns
        return sorted(self.rows.values(),key=lambda row:(row.get('steps',0),row.get('update',0)))


class HistoryStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self.logs, self.result_files = {}, {}
        self.log_scopes = {}
        self.evaluation_merges = {}
        self.metadata_files = OrderedDict()

    def _metadata_json(self, path):
        # Schema/migration audits can be large and are immutable between file
        # changes. Stat every read so replacements and in-place edits invalidate.
        try:
            stat=path.stat()
        except OSError:
            self.metadata_files.pop(path,None)
            return {}
        stamp=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        cached=self.metadata_files.get(path)
        if cached is None or cached[0]!=stamp:
            cached=(stamp,read_json(path));self.metadata_files[path]=cached
        self.metadata_files.move_to_end(path)
        while len(self.metadata_files)>256:self.metadata_files.popitem(last=False)
        return cached[1]

    def path(self,name):
        path = (self.root/name).resolve()
        if path.parent != self.root or not path.is_dir():
            raise ValueError('Invalid training run')
        return path

    def _metadata(self,name):
        path=self.path(name)
        config=self._metadata_json(path/'config.json'); manifest=self._metadata_json(path/'manifest.json')
        if config.get('backend') == 'cuda-jax-ppo':
            gpu=self._metadata_json(path/'gpu_config.json')
            config=dict(config,envs=gpu['batch'],rollout=gpu['rollout'],minibatch=gpu['minibatch'],
                        epochs=gpu['epochs'],hours=gpu['hours'],width=gpu['width'],
                        evaluation_seconds=gpu['evaluation_seconds'],eval_episodes=gpu['evaluation_episodes'])
        launch=read_json(path/'launch.json'); status=continuation_status(path)
        runtime_protocol = {}
        if config.get('backend') in ('cuda-jax-ppo','cuda-jax'):
            runtime_protocol=self._metadata_json(path/'gpu_rule_metadata.json')
        if launch.get('runtime') and config.get('backend') not in ('cuda-jax-ppo','cuda-jax'):
            preflight_path = (Path(launch['runtime_preflight']) if launch.get('runtime_preflight')
                              else Path(launch['runtime'])/'PREFLIGHT.json')
            preflight = self._metadata_json(preflight_path)
            if preflight.get('passed') is True and preflight.get('code_hash') == manifest.get('code_hash'):
                runtime_protocol = preflight.get('protocol', {})
        migration=self._metadata_json(path/'migration.json')
        stopped=read_json(path/'STOP') if (path/'STOP').exists() else None
        phase=status.get('phase','historical')
        if stopped is not None and stopped.get('reason') != 'deadline':phase='paused'
        active=(phase not in ('historical','completed','failed','interrupted','paused')
                and time.time()-status.get('heartbeat',0)<60)
        version=launch.get('model_version','')
        parameters=manifest.get('parameters',launch.get('parameters',status.get('parameters')))
        # Titles come from run.json (sc2shop/runs.py); runs created before it
        # were backfilled by scripts/training/backfill_run_records.py.
        try:record=runs.load(path)
        except ValueError:record=None
        label=runs.title(record, hero=config.get('hero')) if record else launch.get('display_name') or name
        kind=(record or {}).get('kind') or ('distill' if status.get('training_kind')=='supervised-distillation' else 'ppo')
        signature=dict(schema=manifest.get('map_hash'),config={k:config.get(k) for k in PROTOCOL},
                       reward_protocol=launch.get('reward_protocol'))
        protocol=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        def source_run(source):
            if not source or str(source) in ('None','null'):return None
            resume_path=Path(source)
            if not resume_path.is_absolute():resume_path=self.root.parent/resume_path
            resume_path=resume_path.resolve()
            for candidate in resume_path.parents:
                if candidate.parent==self.root:
                    if candidate.name != name and candidate.is_dir():return candidate.name
                    break
            return None
        # A migrated checkpoint is copied into the new run before training, so
        # manifest.resume usually points back to this same directory. The audit
        # records the actual parent and whether optimizer/model state survived.
        retained=set(migration.get('retained',[]))
        map_migration=(migration.get('passed') is True
                       and migration.get('schema_migrated') is True
                       and migration.get('schema_payload_unchanged') is True
                       and set(migration.get('schema_changed_fields',[]))=={'map','rules_fingerprint','hash'}
                       and migration.get('worker_state_observation_rng_exact') is True
                       and migration.get('policy_logits_values_exact') is True
                       and migration.get('optimizer_restore_exact') is True
                       and migration.get('workers_preserved',0)>0
                       and migration.get('continuation_transitions_exact',0)>0
                       and 'config' in retained)
        audited_parent=source_run(migration.get('source'))
        # A step-size change rewrites the optimizer's param groups; the migration
        # then verifies the Adam moments separately and records that exactness.
        optimizer_kept=('optimizer' in retained or migration.get('adam_moments_preserved') is True)
        channel_migration=(migration.get('reward_channels_changed') is True
                           and migration.get('passed') is True
                           and migration.get('actor_parameters_exact') is True
                           and migration.get('actor_adam_exact') is True
                           and migration.get('critic_reinitialized') is True
                           and migration.get('controller_reinitialized') is True
                           and migration.get('verified_actor_parameters',0)>0
                           and {'spec','schema','update','steps'}<=retained)
        expansion = audited_input_expansion(migration, retained,
            self._metadata_json(self.path(audited_parent)/'schema.json') if audited_parent else {},
            self._metadata_json(path/'schema.json'), parameters)
        semantics = audited_input_semantics(migration, retained,
            self._metadata_json(self.path(audited_parent)/'schema.json') if audited_parent else {},
            self._metadata_json(path/'schema.json'), parameters)
        candidate=migration.get('candidate') or {}
        combo_replacement=audited_combo_replacement(migration,retained,
            self._metadata_json(Path(candidate['evaluation'])) if candidate.get('evaluation') else {})
        audit_valid=(launch.get('fresh_initialization') is False and audited_parent is not None
                     and audited_parent==source_run(launch.get('source_checkpoint'))
                     and (combo_replacement or channel_migration or expansion or semantics or ({'model','spec','update','steps'} <= retained and optimizer_kept
                          and ('schema' in retained or map_migration)))
                     and audited_implementation_chain(path, launch, migration.get('code_hash'),
                             manifest.get('code_hash'), migration.get('source_update'))
                     and isinstance(migration.get('source_update'),int)
                     and migration['source_update']==launch.get('initial_update')
                     and migration.get('source_steps')==launch.get('initial_steps'))
        parent=audited_parent if audit_valid else source_run(manifest.get('resume'))
        if launch.get('fresh_initialization') is True or launch.get('separate_curve') is True:parent=None
        origin = progress_origin(launch)
        status = relative_progress(status,origin)
        official=bool(launch) or name.startswith(('python_native_','day1_','day2_','rollout_optimized_','action_rules_'))
        return dict(name=name,label=label,kind=kind,model_version=version,parameters=parameters,
            phase=phase,active=active,steps=status.get('steps',0),update=status.get('update',0),
            total_steps=status.get('total_steps',status.get('steps',0)),step_origin=origin,
            modified=path.stat().st_mtime,started=launch.get('started') or (record or {}).get('started') or status.get('session_started'),
            protocol=protocol,resume_parent=parent,audited_resume=bool(audit_valid),
            audited_map_migration=bool(audit_valid and map_migration),
            audited_expansion=bool(audit_valid and expansion),
            source_schema_hash=migration.get('source_schema_hash'),
            schema_hash=self._metadata_json(path/'schema.json').get('hash'),
            source_parameters=migration.get('old_parameters'),
            source_code_hash=migration.get('source_code_hash'),
            resume_update=migration['source_update'] if audit_valid else None,
            resume_steps=launch.get('initial_steps') if audit_valid else None,
            official=official,config=config,manifest=manifest,
            modifications=describe_modifications(config, runtime_protocol,self._metadata_json(path/'live_rules_status.json')),runtime_protocol=runtime_protocol,
            status=status,eval_status=relative_progress(read_json(path/'eval_status.json'),origin),
            failure=read_json(path/'failure.json'),code_hash=manifest.get('code_hash'))

    def _all_metadata(self):
        result={}
        if self.root.exists():
            for path in self.root.iterdir():
                if path.is_dir() and any((path/f).exists() for f in ('config.json','metrics.jsonl',runs.FILE)):
                    try:result[path.name]=self._metadata(path.name)
                    except (OSError,ValueError):pass
        for item in result.values():
            parent=result.get(item['resume_parent'])
            # Reward/rule changes preserve a model's history when an explicit
            # migration proves full continuation. Weight-only initialization and
            # unaudited implementation changes remain independent experiments.
            compatible=bool(parent and item['code_hash'] and item['code_hash']==parent['code_hash']
                            and item['protocol']==parent['protocol'])
            map_migration=bool(parent and item['audited_map_migration']
                               and item['source_code_hash']==parent['code_hash']
                               and all(item['config'].get(k)==parent['config'].get(k)
                                       for k in PROTOCOL+('observation_encoding',)))
            audited=bool(parent and item['audited_resume']
                         and (item['manifest'].get('map_hash')==parent['manifest'].get('map_hash')
                              or map_migration))
            expansion=bool(parent and item['audited_expansion']
                           and item['source_code_hash']==parent['code_hash']
                           and item['source_schema_hash']==parent['schema_hash']
                           and item['source_parameters']==parent['parameters'])
            if parent and not (expansion or (item['parameters']==parent['parameters'] and (compatible or audited))):
                item['resume_parent']=None
            if item['resume_parent'] not in result:item['resume_parent']=None
        return result

    def _lineage(self,name,metadata):
        lineage=[];visited=set()
        while name and name not in visited:
            visited.add(name);lineage.append(name)
            name=metadata[name]['resume_parent']
        return list(reversed(lineage))

    def runs(self, separate_stages=False):
        with self.lock:
            metadata=self._all_metadata()
            parents={item['resume_parent'] for item in metadata.values() if item['resume_parent']}
            result=[]
            for name,item in metadata.items():
                if name in parents and not separate_stages:continue
                lineage=self._lineage(name,metadata)
                result.append({k:item[k] for k in ('name','label','model_version','parameters','phase','active',
                    'steps','update','modified','started','protocol','official')})
                result[-1]['kind']=item['kind']
                result[-1].update(total_steps=item['total_steps'],step_origin=item['step_origin'])
                result[-1].update(members=[name] if separate_stages else lineage,
                                  ancestors=lineage,root_run=lineage[0])
            return sorted(result,key=lambda item:(-(item['started'] or 0),item['name']))

    def _log(self,name,kind,packed=False):
        path=self.path(name)/(kind+'.jsonl')
        scope = read_scope(self.path(name)) if kind == 'evaluations' else None
        token = scope_identity(scope)
        if path in self.logs and self.log_scopes.get(path) != token:
            del self.logs[path]
        if path not in self.logs:
            metric=kind=='metrics'
            backend=read_json(self.path(name)/'config.json').get('backend') if metric else None
            distillation_config=None
            if backend=='cuda-jax':
                distillation_config=read_json(self.path(name)/'gpu_config.json')
                runtime=read_json(self.path(name)/'launch.json').get('runtime')
                if runtime and not distillation_config:
                    distillation_config=read_json(Path(runtime)/'configs/training/launch-distillation.json')
            compact=lambda row:CachedRecord(compact_metric(row,backend,distillation_config) if metric else compact_evaluation(
                scoped_evaluation(row, scope, self.path(name)/'evaluation-scope-cache'),self.path(name)), metric)
            key=(lambda row:row['update']) if kind=='metrics' else (lambda row:(row['suite'],row['update']))
            self.logs[path]=JsonlHistory(path,compact,key)
            self.log_scopes[path]=token
        records=self.logs[path].read()
        if kind=='metrics' and not any(row['update']==0 for row in records):
            initial=read_json(self.path(name)/'initial-metrics.json')
            if (initial.get('initial_metrics_protocol')=='preupdate-first-rollout-v1'
                    and initial.get('update')==0 and initial.get('steps')==0
                    and initial.get('seconds')==0 and initial.get('training_seconds')==0):
                records=[CachedRecord(compact_metric(initial),True),*records]
        return records if packed else [row.view(full=True) for row in records]

    def _evaluations(self,name,packed=False):
        scope = read_scope(self.path(name))
        rows={(row['suite'],row['update']):row for row in self._log(name,'evaluations',packed=True)}
        for file in (self.path(name)/'eval_results').glob('*.json'):
            try:
                stat=file.stat();stamp=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,scope_identity(scope))
                update=int(file.stem.removeprefix('full_u')) if file.stem.startswith('full_u') and file.stem[6:].isdigit() else None
                summary=self.path(name)/('initial-0.json' if update==0 else f'development-{update}.json')
                stamp+=(summary.stat().st_mtime_ns if summary.exists() else None,)
                cached=self.result_files.get(file)
                if not cached or cached[0]!=stamp:
                    result=read_json(file)
                    if result and 'suite' in result and 'update' in result:
                        key=(result['suite'],result['update']);previous=rows.get(key)
                        cached=(stamp,CachedRecord(compact_evaluation(scoped_evaluation(
                            result, scope, self.path(name)/'evaluation-scope-cache'),self.path(name)),reuse=(previous,) if previous else ()))
                        self.result_files[file]=cached
                    else:continue
                row=cached[1];key=(row['suite'],row['update'])
                previous=rows.get(key)
                if previous is None: rows[key]=row
                else:
                    merged=self.evaluation_merges.get(file)
                    if merged is None or merged[0] is not previous or merged[1] is not row:
                        before,incoming=previous.view(full=True),row.view(full=True)
                        value=merge_evaluation(before,incoming)
                        resolved=row if value==incoming else previous if value==before else CachedRecord(value,reuse=(row,previous))
                        merged=(previous,row,resolved);self.evaluation_merges[file]=merged
                    rows[key]=merged[2]
            except OSError:pass
        records=sorted(rows.values(),key=lambda row:(row.get('steps',0),row.get('update',0)))
        return records if packed else [row.view(full=True) for row in records]

    def _trajectory(self,name,metadata,chart=False):
        lineage=self._lineage(name,metadata);metrics={};evaluations={};same_folder_resumes=0
        origin=metadata[lineage[0]]['step_origin']
        for member in lineage:
            incoming=self._log(member,'metrics',packed=True)
            cutoff=metadata[member]['resume_update']
            if cutoff is None and incoming:cutoff=incoming[0]['update']-1
            if metrics and cutoff is not None:
                metrics={k:v for k,v in metrics.items() if k<=cutoff}
                evaluations={k:v for k,v in evaluations.items() if k[1]<=cutoff}
            for row in incoming:metrics[row['update']]=(row,member)
            for row in self._evaluations(member,packed=True):evaluations[(row['suite'],row['update'])]=(row,member)
        # Session-local clocks restart after resume; the step/update axes already
        # retain their global coordinates. Build a cumulative active-time axis.
        rows=[];offset=0.;previous_seconds=None;previous_total=0.;previous_member=None
        fingerprints=dict(metrics=[],evaluations=[])
        ordered=sorted(metrics.values(),key=lambda pair:(pair[0].get('steps',0),pair[0]['update']))
        for index,(record,member) in enumerate(ordered):
            row=dict(relative_progress(record.view(full=not chart or index==len(ordered)-1),origin),source_run=member);seconds=row.get('seconds')
            if seconds is not None:
                if previous_seconds is not None and (row['source_run']!=previous_member or seconds<previous_seconds):
                    offset=previous_total
                    if row['source_run']==previous_member:same_folder_resumes+=1
                row['training_hours']=(offset+seconds)/3600
                previous_seconds=seconds;previous_total=offset+seconds
                previous_member=row['source_run']
            rows.append(row)
            if chart:fingerprints['metrics'].append(record.fingerprint(member,index==len(ordered)-1,row.get('training_hours'),tuple(origin.values())))
        ordered_evaluations=sorted(evaluations.values(),key=lambda pair:(pair[0].get('steps',0),pair[0].get('update',0)))
        latest={record.get('suite'):record for record,member in ordered_evaluations if record.get('status')=='complete'}
        window_ids={id(record) for record in unified_evaluations([r for r,m in ordered_evaluations])[-10:]}
        detailed=lambda record:latest.get(record.get('suite')) is record or id(record) in window_ids
        eval_rows=[dict(relative_progress(record.view(full=not chart or detailed(record)),origin),source_run=member)
                   for record,member in ordered_evaluations]
        if chart:fingerprints['evaluations']=[record.fingerprint(member,detailed(record),origin=tuple(origin.values()))
                                             for record,member in ordered_evaluations]
        item=metadata[name]
        scope = read_scope(self.path(name))
        heroes = scope['heroes'] if scope else item['config'].get('hero_pool',[])
        transitions=[]
        for parent,member in zip(lineage,lineage[1:]):
            current=metadata[member]
            first=next((row for row in rows if row['source_run']==member),None)
            boundary=current['resume_update']
            if boundary is not None:boundary-=origin['update']
            if boundary is None and first:boundary=first['update']-1
            prior=next((row for row in reversed(rows) if boundary is not None and row['update']<=boundary),None)
            transitions.append(dict(name=member,label=current['label'],update=boundary,
                steps=current['resume_steps']-origin['steps'] if current['resume_steps'] is not None else (prior or first or {}).get('steps'),
                training_hours=(prior or first or {}).get('training_hours'),
                protocol_changed=current['protocol']!=metadata[parent]['protocol']))
        result=dict(name=name,label=item['label'],parameters=item['parameters'],phase=item['phase'],active=item['active'],
            status=item['status'],eval_status=item['eval_status'],failure=item['failure'],config=item['config'],
            step_origin=origin,
            modifications=item['modifications'],runtime_protocol=item['runtime_protocol'],
            protocol=item['protocol'],members=lineage,root_run=lineage[0],
            resume_count=len(lineage)-1+same_folder_resumes,metrics=rows,transitions=transitions,
            evaluation_scope=scope,
            hero_rankings=lineage_rankings(eval_rows,lineage,heroes),
            card_rankings=card_rankings(eval_rows,lineage,heroes),
            evaluation_views=evaluation_views(eval_rows,lineage,heroes),
            evaluations=eval_rows,
            history_coverage=evaluation_coverage(eval_rows),
            complete_history=True,invalid_metric_lines=sum(self.logs[self.path(m)/'metrics.jsonl'].invalid_lines for m in lineage))
        reference=read_json(self.path(name)/'teacher-baseline-reference.json')
        gpu_config=self._metadata_json(self.path(name)/'gpu_config.json')
        if gpu_config.get('teacher_run_name'):
            result['distillation_setup']=dict(router=self._metadata_json(self.path(name)/'router.json'),
                teacher_run=gpu_config['teacher_run_name'],
                loss='KL + 硬标签交叉熵'+(' + 归一化价值损失' if gpu_config.get('value_weight',.5) else '')+(' · 错选加权' if gpu_config.get('error_weight',1)>1 else ''),
                method=gpu_config.get('display_detail'),
                batch=gpu_config.get('batch'),rollout=gpu_config.get('rollout'),
                minibatch=gpu_config.get('minibatch'),updates_per_cycle=gpu_config.get('updates_per_cycle'))
        if reference.get('policy')=='argmax' and all(
                isinstance(reference.get(k),(int,float)) and reference[k]>0
                for k in ('objective','final_power','cases')):
            result['teacher_baseline_reference']=reference
            for index,row in enumerate(eval_rows):
                if row.get('suite')!='full' or row.get('status')!='complete' or not row.get('distillation_retention'):
                    continue
                objective=row.get('statistics',{}).get('mean')
                rounds = row.get('rounds', {})
                final = final_round_value(rounds).get('mean') if rounds else None
                if objective is None or final is None:continue
                row['reference_retention']=dict(objective=objective/reference['objective'],
                                                final_power=final/reference['final_power'])
                if chart:
                    fingerprints['evaluations'][index]=hashlib.sha256(
                        fingerprints['evaluations'][index]+json.dumps(reference,sort_keys=True).encode()).digest()
        if chart:result['_record_digests']=fingerprints
        return result

    def compare(self,names,chart=False):
        if len(names)>12:raise ValueError('Select at most twelve trajectories')
        with self.lock:
            metadata=self._all_metadata();trajectories=[];known=set()
            # A selected ancestor and its selected continuation form one curve.
            selected=set(names)
            for name in names:
                self.path(name)
                if name not in metadata:raise ValueError('Training run not found')
                if any(name in self._lineage(other,metadata)[:-1] for other in selected if other in metadata):continue
                if name not in known:trajectories.append(self._trajectory(name,metadata,chart));known.add(name)
            return dict(now=time.time(),trajectories=trajectories,complete_history=True)

    def compare_stages(self,names,chart=False):
        """Independent colored runs on the inherited global step/time axes."""
        if len(names)>12:raise ValueError('Select at most twelve stages')
        with self.lock:
            metadata=self._all_metadata();trajectories=[]
            for name in dict.fromkeys(names):
                self.path(name)
                if name not in metadata:raise ValueError('Training run not found')
                item=self._trajectory(name,metadata,chart)
                item['ancestors']=item['members']
                item['members']=[name]
                for kind in ('metrics','evaluations'):
                    keep=[i for i,row in enumerate(item[kind])if row['source_run']==name]
                    item[kind]=[item[kind][i]for i in keep]
                    if chart:item['_record_digests'][kind]=[item['_record_digests'][kind][i]for i in keep]
                item['history_coverage']=evaluation_coverage(item['evaluations'])
                item['transitions']=[]
                item['resume_count']=sum(b.get('seconds',0)<a.get('seconds',0)
                    for a,b in zip(item['metrics'],item['metrics'][1:]))
                item['invalid_metric_lines']=self.logs[self.path(name)/'metrics.jsonl'].invalid_lines
                trajectories.append(item)
            return dict(now=time.time(),trajectories=trajectories,complete_history=True,separate_stages=True)
