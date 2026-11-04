import copy
import json
from pathlib import Path
import tempfile
import unittest
import base64
import math
import struct

from sc2shop.rl.dashboard_transport import ChartTransport, evaluation_rows, table
from sc2shop.rl.dashboard_history import HistoryStore


def unpack(table):
    rows=[]
    for values in zip(*table['values']):
        row={}
        for path,value in zip(table['columns'],values):
            if value is None: continue
            keys=path.split('.'); target=row
            for key in keys[:-1]: target=target.setdefault(key,{})
            target[keys[-1]]=value
        rows.append(row)
    return rows


def payload():
    stat=dict(mean=123.45678901234567,ci_low=100.123456789,ci_high=145.678901234,n=88,std=43)
    rows=[dict(update=u,steps=u*100,suite=s,status='complete',
               power_metrics_protocol='raw-and-final-neutral-v1',
               statistics=stat,base_rounds={str(r):dict(stat,mean=r+u/100) for r in range(1,16)},
               rounds={str(r):stat for r in range(1,16)},
               round_power_statistics={str(r):stat for r in range(1,16)})
          for u,s in [(1,'full'),(2,'quick'),(3,'full')]]
    return dict(now=1,trajectories=[dict(name='run',metrics=[dict(update=u,steps=u*100,entropy=u/11) for u in range(1,4)],evaluations=rows)])


class TransportTests(unittest.TestCase):
    def test_parameter_history_and_corrections_survive_projection(self):
        source=payload();rows=source['trajectories'][0]['metrics']
        for i,row in enumerate(rows):
            row.update(learning_rate=1e-4/(i+1),entropy_coefficient=.08*i)
        transport=ChartTransport()
        first=transport.encode(source,{})['trajectories'][0]
        self.assertEqual(unpack(first['metrics']),rows)
        rows[0]['entropy_coefficient']=.01234567890123456
        delta=transport.encode(source,{'run':first['cursor']})['trajectories'][0]
        self.assertEqual(unpack(delta['metrics']),[rows[0]])

    def test_digest_cache_has_a_byte_limit_and_observes_corrections(self):
        source=payload();source['trajectories'][0]['metrics']=[dict(update=i,steps=i,entropy=i/math.pi)for i in range(100)]
        transport=ChartTransport(limit=100,max_cache_bytes=32000)
        for i in range(10):
            source['trajectories'][0]['metrics'][0]['entropy']=i/math.pi
            result=transport.encode(source,{})['trajectories'][0]
            self.assertLessEqual(transport.cache_bytes,32000)
        for identity,records,size in transport.cache.values():
            for values in records.values():
                self.assertTrue(all(isinstance(v,bytes)and len(v)==32 for v in values.values()))
        source['trajectories'][0]['metrics'][0]['entropy']=-123.456
        changed=transport.encode(source,{'run':result['cursor']})['trajectories'][0]
        self.assertFalse(changed['reset'])
        self.assertEqual(unpack(changed['metrics'])[0]['entropy'],-123.456)

    def test_v2_columns_are_lossless_including_negative_zero_sparse_and_large_ints(self):
        rows=[dict(value=i+math.pi,alias=i+math.pi,constant='保留',category=str(i%3),large=2**60+i)for i in range(256)]
        rows[0]['value']=rows[0]['alias']=-0.0;rows[-1]['only_last']=[1,2,3]
        encoded=table(rows,compact=True);columns=[]
        for column in encoded['values']:
            if isinstance(column,list):values=column
            elif 'ref'in column:values=columns[column['ref']]
            elif 'at'in column:
                values=[None]*len(rows)
                for index,value in zip(column['at'],column['values']):values[index]=value
            elif 'constant'in column:values=[column['constant']]*len(rows)
            elif 'dictionary'in column:values=[column['dictionary'][i]for i in column['indices']]
            else:
                data=base64.b64decode(column['f64']);count=len(rows);raw=bytearray(count*8)
                for offset in range(8):raw[offset::8]=data[offset*count:(offset+1)*count]
                values=[None if math.isnan(v)else v for v in struct.unpack('<'+str(count)+'d',raw)]
            columns.append(values)
        restored=unpack(dict(encoded,values=columns))
        self.assertEqual(restored,rows)
        self.assertEqual(struct.pack('d',restored[0]['value']),struct.pack('d',-0.0))
        self.assertTrue(any(isinstance(v,dict)and'f64'in v for v in encoded['values']))
        self.assertTrue(any(isinstance(v,dict)and'ref'in v for v in encoded['values']))
        self.assertTrue(any(isinstance(v,dict)and'at'in v for v in encoded['values']))
        self.assertEqual(encoded['values'][encoded['columns'].index('large')],[r['large']for r in rows])

    def test_metadata_cache_observes_atomic_replacement_and_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'schema.json';store=HistoryStore(root)
            path.write_text(json.dumps(dict(hash='old')),'utf8')
            original=store._metadata_json(path)
            self.assertIs(store._metadata_json(path),original)
            replacement=root/'replacement.json'
            replacement.write_text(json.dumps(dict(hash='new')),'utf8');replacement.replace(path)
            self.assertEqual(store._metadata_json(path),dict(hash='new'))
            path.unlink();self.assertEqual(store._metadata_json(path),{})

    def test_projection_keeps_all_chart_values_and_samples(self):
        original=payload(); saved=copy.deepcopy(original)
        result=ChartTransport().encode(original,{})['trajectories'][0]
        self.assertTrue(result['reset'])
        self.assertEqual(unpack(result['metrics']),original['trajectories'][0]['metrics'])
        rows=unpack(result['evaluations'])
        self.assertEqual(len(rows),3)
        for old,new in zip(original['trajectories'][0]['evaluations'],rows):
            self.assertEqual(new['power_metrics_protocol'], old['power_metrics_protocol'])
            for kind in ('base_rounds','rounds','round_power_statistics'):
                for r in ('10','15'):
                    for key in ('mean','ci_low','ci_high','n'):
                        self.assertEqual(old[kind][r][key],new[kind][r][key])
        for row in rows[1:]: self.assertEqual(len(row['base_rounds']),15)
        self.assertEqual(original,saved)

    def test_delta_handles_append_correction_removal_and_latest_curve(self):
        transport=ChartTransport(); source=payload()
        first=transport.encode(source,{})['trajectories'][0]
        unchanged=transport.encode(source,{'run':first['cursor']})['trajectories'][0]
        self.assertFalse(unchanged['reset'])
        self.assertEqual(unchanged['metrics']['count'],0)
        self.assertEqual(unchanged['evaluations']['count'],0)
        t=source['trajectories'][0]
        t['metrics'][0]['entropy']=99.12345678901234
        t['metrics'].pop(1)
        t['metrics'].append(dict(update=4,steps=400,entropy=.8))
        t['evaluations'].append(dict(t['evaluations'][-1],update=4,steps=400))
        delta=transport.encode(source,{'run':first['cursor']})['trajectories'][0]
        self.assertEqual(delta['metrics']['removed'],['2'])
        self.assertEqual([r['update'] for r in unpack(delta['metrics'])],[1,4])
        # The previous point stays detailed inside the rolling ten-point window.
        self.assertEqual([r['update'] for r in unpack(delta['evaluations'])],[4])
        current={str(r['update']):r for r in unpack(first['metrics'])}
        for key in delta['metrics']['removed']: current.pop(key)
        for row in unpack(delta['metrics']): current[str(row['update'])]=row
        self.assertEqual(list(current.values()),t['metrics'])

    def test_eviction_restart_and_separate_stage_force_full_reset(self):
        transport=ChartTransport(limit=1); source=payload()
        first=transport.encode(source,{})['trajectories'][0]
        other=copy.deepcopy(source);other['trajectories'][0]['name']='other'
        transport.encode(other,{})
        for store,stages in [(transport,False),(ChartTransport(),False),(ChartTransport(),True)]:
            self.assertTrue(store.encode(source,{'run':first['cursor']},stages)['trajectories'][0]['reset'])
        transport=ChartTransport();transport.encode(source,{})
        self.assertTrue(transport.encode(source,{'run':first['cursor']},True)['trajectories'][0]['reset'])

    def test_failure_is_not_a_zero_score_and_empty_history(self):
        source=payload();source['trajectories'][0]['evaluations'].append(dict(update=4,steps=400,suite='full',status='failed'))
        rows=evaluation_rows(source['trajectories'][0]['evaluations'])
        self.assertEqual(rows[-1]['status'],'failed')
        self.assertNotIn('statistics',rows[-1])
        self.assertEqual(len(rows[-2]['base_rounds']),15)
        source['trajectories'][0].update(metrics=[],evaluations=[])
        self.assertEqual(ChartTransport().encode(source,{})['trajectories'][0]['metrics']['count'],0)


if __name__=='__main__': unittest.main()
