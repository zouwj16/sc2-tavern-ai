from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sc2shop.launching import jobs


class RecoveryResourcesTest(unittest.TestCase):
    def plan(self, *, failed=(), selected=None, busy=(), reserved=(), locked=(), memory=None):
        snapshot=dict(gpus=[dict(index=i,uuid=f'GPU-{i}',node=0,free_mb=(memory or {}).get(i,20000),
            pids=[100+i] if i in busy else [],reserved=i in reserved,locked=i in locked) for i in range(3)],
            busy_cpus=[],cores=[dict(key=[0,i],cpus=[i],node=0) for i in range(6)])
        request=dict(root='unused',lock_root='unused',kind='train',reserved_gpus=list(reserved),
            selected_gpus=selected,selected_cpus=None,minimum_gpu_memory_mb=8192,
            minimum_available_ram_gb=1,minimum_free_disk_gb=1,deprioritized_gpu_uuids=list(failed))
        with patch('sc2shop.launching.resources.inspect_host',return_value=snapshot), \
             patch.dict('sys.modules',psutil=SimpleNamespace(virtual_memory=lambda:SimpleNamespace(available=1<<40))), \
             patch.object(jobs.shutil,'disk_usage',return_value=SimpleNamespace(free=1<<40)):
            return jobs.resource_plan(request)

    def test_retry_prefers_an_untried_device_and_keeps_normal_order_without_failures(self):
        self.assertEqual(self.plan()['gpus'][0]['index'],0)
        self.assertEqual(self.plan(failed=['GPU-0'])['gpus'][0]['index'],1)
        self.assertEqual(self.plan(failed=['GPU-0','GPU-1'])['gpus'][0]['index'],2)

    def test_preference_never_selects_a_busy_reserved_locked_or_small_device(self):
        for constraints in (dict(busy=[1]),dict(reserved=[1]),dict(locked=[1]),dict(memory={1:100})):
            with self.subTest(constraints=constraints):
                self.assertEqual(self.plan(failed=['GPU-0'],**constraints)['gpus'][0]['index'],2)

    def test_single_available_device_remains_recoverable(self):
        self.assertEqual(self.plan(failed=['GPU-0'],busy=[1,2])['gpus'][0]['index'],0)
        self.assertEqual(self.plan(failed=['GPU-0','GPU-1','GPU-2'])['gpus'][0]['index'],0)

    def test_explicit_operator_choice_still_takes_precedence(self):
        self.assertEqual(self.plan(failed=['GPU-0'],selected=[0])['gpus'][0]['index'],0)
        with self.assertRaises(ValueError):self.plan(failed=['GPU-0'],selected=[1],busy=[1])


if __name__=='__main__':unittest.main()
