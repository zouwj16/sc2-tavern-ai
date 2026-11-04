"""Run names, run.json registration and generated dashboard titles."""
import json
from pathlib import Path
import tempfile
import unittest

from sc2shop import runs


class NameTests(unittest.TestCase):
    def test_valid_names(self):
        self.assertEqual(runs.parse('race-t-finetune-20261020-2'),
                         dict(target='race-t', purpose='finetune', date='20261020', index='2'))
        self.assertEqual(runs.parse('hero-evolution-chamber-specialist-20261020')['target'],
                         'hero-evolution-chamber')
        self.assertIsNone(runs.parse('student-distill-20261020')['index'])
        # Every --lane of scripts/start.py yields a valid default name.
        for lane in 'pztn':
            self.assertEqual(runs.parse('race-%s-finetune-20261020-7' % lane)['target'], 'race-'+lane)

    def test_invalid_names(self):
        for name in ('forge-student-lr5e5-4h-20261020', 'race-x-rl-20261020', 'student-distill-20261340',
                     'student-distill-20261020-0', 'hero--rl-20261020', 'mixed-rl-2026102'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                runs.parse(name)

    def test_titles(self):
        self.assertEqual(runs.title(dict(name='race-t-finetune-20261020-2', display={})), 'T 倾向 · 微调 · 10-20#2')
        self.assertEqual(runs.title(dict(name='hero-liberator-specialist-20261020',
                                         display=dict(target='解放者', detail='卡池3'))),
                         '解放者 · 专项 · 卡池3 · 10-20')
        self.assertEqual(runs.title(dict(name='hero-forge-rl-20261020', display={})), 'forge · 强化学习 · 10-20')
        self.assertEqual(runs.title(dict(name='anything', legacy=True, display=dict(title='旧'))), '旧')


class RegisterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_register_writes_once_and_resume_keeps_it(self):
        run = self.root/'student-distill-20261020'
        first = runs.register(run, 'distill', task='t.json', display=dict(detail='卡池3'), started=1.)
        self.assertEqual(runs.load(run), first)
        self.assertEqual(runs.register(run, 'distill', started=2.)['started'], 1.)
        with self.assertRaisesRegex(ValueError, 'parent'):
            runs.register(run, 'distill', parent='other')

    def test_register_refuses_bad_records(self):
        with self.assertRaisesRegex(ValueError, 'does not follow'):
            runs.register(self.root/'liberator-lr1e4-8h', 'ppo')
        with self.assertRaisesRegex(ValueError, 'kind'):
            runs.register(self.root/'student-distill-20261020', 'sft')
        with self.assertRaisesRegex(ValueError, 'legacy'):
            runs.register(self.root/'student-distill-20261020', 'distill', display=dict(title='x'))
        with self.assertRaisesRegex(ValueError, 'budget'):
            runs.register(self.root/'student-distill-20261020', 'distill', budget=dict(updates=3))
        self.assertFalse((self.root/'student-distill-20261020').exists())

    def test_backfill_never_overwrites(self):
        run = self.root/'forge-student-lr5e5-4h-20261020'
        run.mkdir()
        record = runs.backfill(run, 'ppo', '锻炉学生专项', started=3.)
        self.assertEqual(runs.title(record), '锻炉学生专项')
        self.assertEqual(runs.backfill(run, 'ppo', 'other')['display']['title'], '锻炉学生专项')
        (run/'run.json').write_text(json.dumps(dict(record, name='x')), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'differs from its directory'):
            runs.load(run)


if __name__ == '__main__':
    unittest.main()
