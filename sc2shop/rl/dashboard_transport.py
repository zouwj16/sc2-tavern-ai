"""Lossless chart projection and bounded, correction-aware history deltas.

Full research statistics remain available from /api/compare. This transport
retains every chart sample, without rounding or downsampling.
"""
from collections import OrderedDict
import hashlib
import json
import threading
import base64
import math
import struct
import sys
from .dashboard_rankings import unified_evaluations


STATS = ('mean', 'ci_low', 'ci_high', 'n')
SUMMARY = ('statistics', 'net_objective_statistics', 'power_floor_penalty_statistics', 'late_statistics', 'early_statistics',
           'base_late_statistics', 'base_early_statistics', 'round10_tavern_statistics', 'final_unit_count_statistics')
METRIC_HISTORY = ('update','steps','training_hours','entropy','explained_variance',
                  'preupdate_explained_variance','preupdate_normalized_value_error','policy_frozen',
                  'kl','clip_fraction','policy_loss','value_loss','samples_per_second',
                  'sampling_samples_per_second','optimizer_samples_per_second',
                  'supervised_loss','legacy_soft_ce_loss','learning_rate','entropy_coefficient','global_batch',
                  'sampling_seconds','learning_seconds','teacher_history_rows','correction_rows',
                  'replay_seconds','unique_training_rows','sample_reuse','teacher_reservoir_rows',
                  'sample_policy_kl','sample_hard_ce','sample_teacher_entropy','sample_value_mse','sample_action_agreement',
                  'fixed_policy_kl','fixed_hard_ce','fixed_teacher_entropy','fixed_value_mse','fixed_action_agreement','newly_retained_rows',
                  'held_kl','held_top1','train_kl','train_top1','reference_kl_coefficient','reference_kl_loss')


def evaluation_rows(rows):
    window_ids={id(row) for row in unified_evaluations(rows)[-10:]}
    latest = {}
    for row in rows:
        if row.get('status') == 'complete':
            latest[row.get('suite')] = row
    result = []
    for row in rows:
        projected = {key:row[key] for key in
                     ('update','steps','suite','suite_id','status','source_run','power_metrics_protocol',
                      'distillation_retention','distillation_comparison','reference_retention','training_kind','policy','evaluation_role') if key in row}
        for key in SUMMARY:
            if key in row:
                projected[key] = {k:v for k,v in row[key].items() if k in STATS}
        for key in ('base_rounds', 'rounds', 'round_power_statistics'):
            if key not in row:
                continue
            full = (latest.get(row.get('suite')) is row or id(row) in window_ids) and key != 'rounds'
            projected[key] = {str(r):{k:v for k,v in stat.items() if k in STATS}
                              for r,stat in row[key].items()
                              if full or str(r) in ('10','15','16')}
        result.append(projected)
    return result


def flatten(row, prefix=''):
    out = {}
    for key, value in row.items():
        path = prefix + str(key)
        if isinstance(value, dict):
            out.update(flatten(value, path+'.'))
        else:
            out[path] = value
    return out


def packed_column(indices, values, count):
    if len(indices)*4 < count:
        value = dict(at=indices, values=values)
        encoded = json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
        return value, hashlib.sha256(b'sparse'+encoded).digest()
    column = values if len(indices)==count else [None]*count
    if len(indices)!=count:
        for index,value in zip(indices,values):column[index]=value
    encoded = json.dumps(column,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    identity = hashlib.sha256(b'dense'+encoded).digest()
    if column and all(type(value) is type(column[0]) and value==column[0]
                      and (not isinstance(value,float) or value!=0 or math.copysign(1,value)==math.copysign(1,column[0]))
                      for value in column): return dict(constant=column[0]),identity
    if all(value is None or isinstance(value,str) for value in column):
        vocabulary=list(dict.fromkeys(column))
        if len(vocabulary)*2 < count:
            positions={value:i for i,value in enumerate(vocabulary)}
            return dict(dictionary=vocabulary,indices=[positions[value] for value in column]),identity
    if count>=128 and all(value is None or type(value) is float and math.isfinite(value)
                         or type(value) is int and abs(value)<=2**53-1 for value in column):
        raw=struct.pack('<'+str(count)+'d',*(float('nan') if value is None else value for value in column))
        shuffled=b''.join(raw[offset::8] for offset in range(8))
        binary=base64.b64encode(shuffled).decode('ascii')
        if len(binary)+12 < len(encoded):return dict(f64=binary),identity
    return column,identity


def table(rows, compact=False):
    columns={}
    for index,row in enumerate(rows):
        for path,value in flatten(row).items():
            indices,values=columns.setdefault(path,([],[]))
            if value is not None:indices.append(index);values.append(value)
    keys=sorted(columns); count=len(rows); output=[]; seen={}
    # Null represents absent optional chart values. Charts already treat both
    # as missing; no numeric value or precision is changed.
    for key in keys:
        indices,values=columns[key]
        if compact and count>=32:
            value,identity=packed_column(indices,values,count)
            if identity in seen:value=dict(ref=seen[identity])
            else:seen[identity]=len(output)
        else:
            value=[None]*count
            for index,item in zip(indices,values):value[index]=item
        output.append(value)
    return dict(columns=keys,values=output,count=count)


def record_key(row, kind):
    return str(row['update']) if kind == 'metrics' else row['suite']+':'+str(row['update'])


class ChartTransport:
    def __init__(self, limit=16, max_cache_bytes=32*1024*1024):
        self.cache = OrderedDict()
        self.limit = limit
        self.lock = threading.Lock()
        self.max_cache_bytes=max_cache_bytes
        self.cache_bytes=0

    def encode(self, payload, cursors, stages=False, compact=False):
        output = {k:v for k,v in payload.items() if k != 'trajectories'}
        output.update(format='chart-columns-v2' if compact else 'chart-columns-v1', trajectories=[])
        with self.lock:
            for source in payload['trajectories']:
                name = source['name']
                metrics=source['metrics']
                rows = dict(metrics=[dict(row) if i==len(metrics)-1 else
                                     {k:row[k] for k in METRIC_HISTORY if k in row}
                                     for i,row in enumerate(metrics)],
                            evaluations=evaluation_rows(source['evaluations']))
                hints=source.get('_record_digests')
                if hints and any(len(hints[kind])!=len(records)for kind,records in rows.items()):
                    raise ValueError('Mismatched history fingerprints')
                serial = {kind:{record_key(row,kind):hints[kind][i] if hints else
                                hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).digest()
                                for i,row in enumerate(records)} for kind,records in rows.items()}
                identity = (name, bool(stages))
                digest=hashlib.sha256(repr(identity).encode())
                for kind,records in serial.items():
                    digest.update(kind.encode())
                    for key,value in records.items():digest.update(key.encode()+b'\0'+value)
                token=digest.hexdigest()[:24]
                previous = self.cache.get(cursors.get(name))
                previous = previous[1] if previous and previous[0] == identity else None
                target = {k:v for k,v in source.items() if k not in rows and k!='_record_digests'}
                target.update(cursor=token, reset=previous is None)
                for kind,records in rows.items():
                    old = previous[kind] if previous else {}
                    changed = [row for row in records if old.get(record_key(row,kind)) != serial[kind][record_key(row,kind)]]
                    target[kind] = dict(table(changed,compact), removed=[k for k in old if k not in serial[kind]])
                size=sum(sys.getsizeof(records)+sum(sys.getsizeof(key)+sys.getsizeof(value) for key,value in records.items())
                         for records in serial.values())
                replaced=self.cache.pop(token,None)
                if replaced:self.cache_bytes-=replaced[2]
                self.cache[token] = (identity,serial,size)
                self.cache_bytes+=size
                self.cache.move_to_end(token)
                while len(self.cache) > self.limit or self.cache_bytes>self.max_cache_bytes:
                    self.cache_bytes-=self.cache.popitem(last=False)[1][2]
                output['trajectories'].append(target)
        return output
