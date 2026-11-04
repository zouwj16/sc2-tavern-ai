"""Check actual chart transport, independently of training process readiness."""
import json
import time
import urllib.parse
import urllib.request


def verify(run, base_url='http://127.0.0.1:18767'):
    def fetch(route):
        with urllib.request.urlopen(base_url+route,timeout=10) as response:
            return json.load(response)
    matches=[r for r in fetch('/api/runs') if run.name in r.get('members',[r['name']])]
    if len(matches)!=1:raise ValueError('Run is not uniquely registered in the live dashboard')
    data=fetch('/api/chart-data?'+urllib.parse.urlencode(dict(names=matches[0]['name'])))
    rows=[r for r in data['trajectories'] if run.name in r.get('members',[r['name']])]
    if len(rows)!=1:raise ValueError('Chart endpoint did not return this run')
    row=rows[0];evaluations=row['evaluations'];metrics=row['metrics']
    if not evaluations['count'] or not metrics['count']:
        raise ValueError('Waiting for visible evaluation and optimizer curve samples')
    if 'statistics.mean' not in evaluations['columns']:
        raise ValueError('Chart transport is missing the model score column')
    return dict(passed=True,checked_at=time.time(),run=run.name,
                evaluation_points=evaluations['count'],metric_points=metrics['count'],
                history_coverage=row.get('history_coverage',{}))


class PublicationProbe:
    """Retry UI publication failures without interrupting the learner or its leases."""
    def __init__(self,run):
        self.run=run;self.next_check=0.;self.result=dict(passed=False,state='pending')

    def poll(self):
        if self.result['passed'] or time.monotonic()<self.next_check:return self.result
        self.next_check=time.monotonic()+30
        try:self.result=verify(self.run)
        except Exception as error:
            self.result=dict(passed=False,state='pending',checked_at=time.time(),error=str(error))
        from sc2shop.rl.monitoring import atomic_json
        atomic_json(self.run/'dashboard_publication.json',self.result)
        return self.result
