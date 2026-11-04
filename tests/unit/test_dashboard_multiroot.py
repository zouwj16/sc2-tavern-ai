import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sc2shop import runs
from sc2shop.rl import dashboard
from sc2shop.rl.dashboard import MultiRootData
from tests.unit.test_dashboard_history import run
from tests.unit.test_dashboard_history import write

class MultiRootTests(unittest.TestCase):
    def test_start_order_is_global_across_storage_roots(self):
        with tempfile.TemporaryDirectory() as folder:
            a=Path(folder)/'a';b=Path(folder)/'b';a.mkdir();b.mkdir()
            old=run(a,'old',[1]);new=run(b,'new',[1])
            write(old/'launch.json',dict(started=100))
            write(new/'launch.json',dict(started=200))
            self.assertEqual([r['name'] for r in MultiRootData([a,b]).runs()],['new','old'])

    def test_independent_roots_compare_and_live(self):
        with tempfile.TemporaryDirectory() as folder:
            a=Path(folder)/'a';b=Path(folder)/'b';a.mkdir();b.mkdir()
            run(a,'old',[1,2]);run(b,'new',[1,2,3])
            data=MultiRootData([a,b])
            self.assertEqual({r['name'] for r in data.runs()}, {'old','new'})
            self.assertEqual([r['name'] for r in data.compare(['new','old'])['trajectories']], ['new','old'])
            self.assertEqual(data.live(['new'])['runs'][0]['status']['update'],3)
            self.assertEqual(len(data.compare_stages(['old','new'])['trajectories']),2)
            with self.assertRaises(ValueError):data.live(['../outside'])
            with self.assertRaises(ValueError):data.live(['missing'])
            run(b,'old',[1])
            with self.assertRaises(ValueError):data.live(['old'])
            with self.assertRaises(ValueError):data.runs()

    def test_scan_finds_roots_created_later_and_titles_from_run_json(self):
        with tempfile.TemporaryDirectory() as folder:
            parent=Path(folder);(parent/'runs').mkdir();(parent/'releases').mkdir()
            run(parent/'runs','old',[1])
            data=MultiRootData([],scan=[parent])
            self.assertEqual([r['name'] for r in data.runs()],['old'])
            pool=parent/'runs-hero-pool';pool.mkdir()
            run(pool,'hero-liberator-specialist-20261020',[1,2])
            runs.register(pool/'hero-liberator-specialist-20261020','ppo',display=dict(target='解放者'))
            with patch.object(dashboard,'RESCAN_SECONDS',0):
                rows={r['name']:r for r in data.runs()}
            self.assertEqual(set(rows),{'old','hero-liberator-specialist-20261020'})
            self.assertEqual(rows['hero-liberator-specialist-20261020']['label'],'解放者 · 专项 · 10-20')
            self.assertEqual(rows['hero-liberator-specialist-20261020']['kind'],'ppo')
            self.assertEqual(rows['old']['label'],'old')
            self.assertEqual(data.live(['hero-liberator-specialist-20261020'])['runs'][0]['status']['update'],2)

if __name__=='__main__':unittest.main()
