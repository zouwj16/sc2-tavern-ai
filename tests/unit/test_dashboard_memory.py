import copy
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from sc2shop.rl.dashboard_history import CachedRecord, HistoryStore
from sc2shop.rl.dashboard_transport import ChartTransport
from tests.unit.test_dashboard_history import run, write
from tests.unit.test_dashboard_transport import unpack


class MemoryTests(unittest.TestCase):
    def test_fingerprints_track_inherited_clock_changes_and_stage_filtering(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);parent=run(root,'parent',[1],seconds=lambda _:10)
            run(root,'child',[2],resume=str(parent/'latest.pt'),seconds=lambda _:4)
            store=HistoryStore(root);transport=ChartTransport()
            first=transport.encode(store.compare(['child'],chart=True),{})['trajectories'][0]
            path=parent/'metrics.jsonl';row=json.loads(path.read_text());row['seconds']=20
            path.write_text(json.dumps(row)+'\n','utf8')
            changed=transport.encode(store.compare(['child'],chart=True),{'child':first['cursor']})['trajectories'][0]
            metrics=unpack(changed['metrics'])
            self.assertEqual([row['update']for row in metrics],[1,2])
            self.assertEqual(metrics[-1]['training_hours'],24/3600)
            stage=transport.encode(store.compare_stages(['child'],chart=True),{},stages=True)['trajectories'][0]
            self.assertEqual([row['update']for row in unpack(stage['metrics'])],[2])

    def test_recent_window_keeps_previous_round_curve_without_resend(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=run(root,'trial',[1,2]);log=path/'evaluations.jsonl'
            row=dict(update=1,steps=16,suite='full',suite_id='same',status='complete',
                     base_rounds={str(r):dict(mean=r,n=2)for r in range(1,16)})
            log.write_text(json.dumps(row)+'\n','utf8');store=HistoryStore(root);transport=ChartTransport()
            first=transport.encode(store.compare(['trial'],chart=True),{})['trajectories'][0]
            with log.open('a',encoding='utf8')as f:f.write(json.dumps(dict(row,update=2,steps=32))+'\n')
            delta=transport.encode(store.compare(['trial'],chart=True),{'trial':first['cursor']})['trajectories'][0]
            # The last ten evaluations keep full round curves, so the previous latest row is unchanged.
            rows=unpack(delta['evaluations']);self.assertEqual([row['update']for row in rows],[2])
            self.assertEqual(len(rows[0]['base_rounds']),15)
            self.assertEqual(len(unpack(first['evaluations'])[0]['base_rounds']),15)

    def test_metric_cache_restores_unplotted_fields_and_float_bits(self):
        row=dict(update=1,steps=123,seconds=9,entropy=-0.0,
                 live_rules=dict(text='保留全部历史'*3000),future_field=[None,True,2**60,math.pi])
        record=CachedRecord(row,metric=True)
        self.assertNotIn('live_rules',record.summary)
        self.assertLess(len(record.details),len(json.dumps(row))/10)
        self.assertEqual(record.view(full=True),row)
        self.assertEqual(struct.pack('d',record.view(full=True)['entropy']),struct.pack('d',-0.0))

    def test_evaluation_cache_retains_all_rounds_and_reuses_equal_statistics(self):
        row=dict(suite='full',update=1,steps=1,status='complete',statistics=dict(mean=math.pi,n=2),
                 base_rounds={str(r):dict(mean=r+math.pi,n=2) for r in range(1,16)},
                 future_field=dict(value=7))
        first=CachedRecord(row);second=CachedRecord(copy.deepcopy(row),reuse=(first,))
        self.assertEqual(set(second.summary['base_rounds']),{'10','15'})
        self.assertEqual(second.view(full=True),row)
        self.assertIs(second.summary['statistics'],first.summary['statistics'])
        self.assertIs(second.details,first.details)

    def test_chart_view_and_full_research_view_produce_identical_legacy_charts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=run(root,'trial',[1,2,3])
            metrics=[dict(update=i,steps=i*16,seconds=i*2,entropy=i/math.pi,
                          future_field=dict(note='完整保留',value=i)) for i in (1,2,3)]
            (path/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in metrics),'utf8')
            evaluations=[dict(update=i,steps=i*16,suite=suite,suite_id='same',status='complete',
                statistics=dict(mean=i,n=2),hero_power_statistics=dict(A=dict(mean=i,n=2)),
                future_field=dict(value=i),base_rounds={str(r):dict(mean=r+i,n=2)for r in range(1,16)})
                for i,suite in [(1,'full'),(2,'quick'),(3,'full')]]
            (path/'evaluations.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in evaluations),'utf8')
            store=HistoryStore(root);full=store.compare(['trial']);chart=store.compare(['trial'],chart=True)
            self.assertEqual(full['trajectories'][0]['metrics'][0]['future_field'],metrics[0]['future_field'])
            self.assertNotIn('future_field',chart['trajectories'][0]['metrics'][0])
            self.assertEqual(chart['trajectories'][0]['metrics'][-1]['future_field'],metrics[-1]['future_field'])
            self.assertEqual([e['future_field']for e in full['trajectories'][0]['evaluations']],
                             [e['future_field']for e in evaluations])
            packets=[ChartTransport().encode(value,{})['trajectories'][0]for value in (full,chart)]
            for packet in packets:
                packet.pop('cursor');self.assertNotIn('_record_digests',packet)
            self.assertEqual(*packets)

    def test_cached_result_merge_tracks_log_corrections_and_file_replacements(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=run(root,'trial',[1])
            row=dict(update=1,steps=16,suite='full',suite_id='same',status='complete',statistics=dict(mean=100,n=2))
            log=path/'evaluations.jsonl';log.write_text(json.dumps(row)+'\n','utf8')
            result=path/'eval_results/full.json';write(result,{k:v for k,v in row.items()if k!='statistics'})
            store=HistoryStore(root)
            self.assertEqual(store._evaluations('trial')[0]['statistics']['mean'],100)
            row['statistics']['mean']=200
            with log.open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
            self.assertEqual(store._evaluations('trial')[0]['statistics']['mean'],200)
            write(result,dict(row,statistics=dict(mean=300,n=2),future_field=dict(value=7)))
            self.assertEqual(store._evaluations('trial')[0]['statistics']['mean'],300)
            self.assertEqual(store._evaluations('trial')[0]['future_field'],dict(value=7))
            result.unlink()
            self.assertEqual(store._evaluations('trial')[0]['statistics']['mean'],200)
