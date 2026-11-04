import gzip
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.parse
import urllib.request

from tests.unit.test_dashboard_history import run


class StandbyTests(unittest.TestCase):
    def test_promotion_preserves_the_warmed_history_cursor_and_pid(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);run(root,'trial',list(range(1,40)))
            def free_port():
                with socket.socket() as probe:
                    probe.bind(('127.0.0.1',0));return probe.getsockname()[1]
            primary,standby=free_port(),free_port();marker=root/'activate'
            command=[sys.executable,'-m','sc2shop.rl.dashboard','--runs',str(root),'--port',str(primary),
                     '--standby-port',str(standby),'--activate-file',str(marker)]
            with (root/'server.log').open('wb') as log:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                def get(port,query):
                    request=urllib.request.Request(f'http://127.0.0.1:{port}'+query,headers={'Accept-Encoding':'gzip'})
                    with urllib.request.urlopen(request,timeout=10) as response:
                        data=response.read()
                        return json.loads(gzip.decompress(data)if response.headers.get('Content-Encoding')=='gzip'else data)
                def ready(port):
                    for _ in range(100):
                        if process.poll()is not None:self.fail((root/'server.log').read_text())
                        try:return get(port,'/api/runs')
                        except OSError:time.sleep(.05)
                    self.fail('Dashboard did not start')
                try:
                    ready(standby)
                    first=get(standby,'/api/chart-data?names=trial&compact=1')
                    token=first['trajectories'][0]['cursor'];marker.write_text('activate')
                    ready(primary)
                    query='/api/chart-data?'+urllib.parse.urlencode(dict(names='trial',compact=1,cursors=json.dumps(dict(trial=token))))
                    current=get(primary,query)['trajectories'][0]
                    self.assertFalse(current['reset']);self.assertEqual(current['metrics']['count'],0)
                    self.assertEqual(process.poll(),None)
                    self.assertEqual(get(primary,'/api/chart-data?names=trial')['format'],'chart-columns-v1')
                    self.assertEqual(get(primary,'/api/chart-data?names=trial&compact=1')['format'],'chart-columns-v2')
                finally:
                    process.terminate();process.wait(timeout=10)
