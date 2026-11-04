from collections import namedtuple
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import threading

from sc2shop.rl.dashboard import Data
from sc2shop.rl.dashboard import host_resources


Times = namedtuple('Times', 'user nice system idle iowait irq softirq steal guest guest_nice')


def test_all_physical_gpus_and_system_cpu_survive_http_thread_changes(tmp_path):
    cpu = Mock(side_effect=[Times(100, 0, 50, 800, 50, 0, 0, 0, 20, 0),
                            Times(140, 0, 60, 845, 55, 0, 0, 0, 25, 0)])
    psutil = SimpleNamespace(cpu_times=cpu, cpu_count=lambda: 128,
        virtual_memory=lambda: SimpleNamespace(percent=25., used=32*1024**3, total=128*1024**3))
    rows = ['7, "GPU, seven", [N/A], 512, 32768, [N/A]'] + [
        f'{i}, NVIDIA RTX 5090, {i*10}, {i*1024}, 32768, 40' for i in range(7)]
    result = SimpleNamespace(returncode=0, stdout='\n'.join(rows)+'\n')
    data = Data(tmp_path)
    # Exercise the psutil path on every host; Linux would otherwise read the real /proc counters.
    with patch.dict('sys.modules', psutil=psutil), patch('sc2shop.rl.dashboard.sys.platform', 'win32'),             patch('sc2shop.rl.dashboard.os.cpu_count', return_value=128),             patch('sc2shop.rl.dashboard.subprocess.run', return_value=result) as query:
        with patch('sc2shop.rl.dashboard.time.time', return_value=100):
            first = data.hardware()
            assert first['cpu_percent'] is None  # No invented zero before a delta exists.
            assert data.hardware() is first
            assert query.call_count == 1
        samples = []
        with patch('sc2shop.rl.dashboard.time.time', return_value=106):
            thread = threading.Thread(target=lambda: samples.append(data.hardware()))
            thread.start()
            thread.join()
        hardware = samples[0]
        assert hardware['cpu_percent'] == 50.
        assert hardware['cpu_count'] == 128
        assert hardware['ram_used_gb'] == 32
        assert hardware['ram_total_gb'] == 128
        assert [g['index'] for g in hardware['gpus']] == list(range(8))
        assert hardware['gpus'][6]['percent'] == 60.
        assert hardware['gpus'][7]['name'] == 'GPU, seven'
        assert hardware['gpus'][7]['percent'] is None
        assert hardware['gpus'][7]['temperature'] is None
        assert hardware['gpus'][7]['used_mb'] == 512
        assert query.call_count == 2  # One query for all devices per cached sample.
        assert '-i' not in query.call_args.args[0]
        json.dumps(hardware, allow_nan=False)


def test_cpu_and_ram_are_available_without_nvidia_smi(tmp_path):
    psutil = SimpleNamespace(cpu_times=lambda: Times(100, 0, 50, 800, 50, 0, 0, 0, 20, 0), cpu_count=lambda: 128,
        virtual_memory=lambda: SimpleNamespace(percent=25., used=32*1024**3, total=128*1024**3))
    with patch.dict('sys.modules', psutil=psutil), patch('sc2shop.rl.dashboard.subprocess.run', side_effect=FileNotFoundError):
        hardware = Data(tmp_path).hardware()
    assert hardware['gpus'] == []
    assert hardware['cpu_count'] > 0
    assert hardware['ram_total_gb'] > 0


def test_linux_host_counters_need_no_psutil_or_gpu_driver():
    def read(path):
        if path.as_posix() == '/proc/stat':
            return 'cpu 100 0 50 800 50 0 0 0 20 0\ncpu0 1 2 3\n'
        assert path.as_posix() == '/proc/meminfo'
        return 'MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n'
    with patch('sc2shop.rl.dashboard.sys.platform', 'linux'), patch('sc2shop.rl.dashboard.Path.read_text', read), patch('sc2shop.rl.dashboard.os.cpu_count', return_value=128), patch.dict('sys.modules', psutil=None):
        counters, memory = host_resources()
    assert counters == (1000, 850)
    assert memory == dict(cpu_count=128, ram_used_gb=32, ram_total_gb=128, ram_percent=25)
