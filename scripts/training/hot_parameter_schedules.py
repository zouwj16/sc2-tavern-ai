"""Drive several scalar curves sequentially through the existing hot publisher."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--interval', type=float, default=30)
    args = parser.parse_args()
    # Maintenance distributions can contain these tools without a local sc2shop package.
    sys.path.insert(0, str(args.source))
    from scripts.training.hot_parameter_schedule import tick
    from sc2shop.rl.monitoring import atomic_json
    from sc2shop.rl.parameter_schedule import normalize
    entries = read(args.bundle)['jobs']
    jobs = [read(item['job']) for item in entries]
    states = [read(item['state']) if Path(item['state']).exists() else {} for item in entries]
    for job in jobs:
        normalize({job['parameter']: job['spec']})

    def publish(run, parameter, value, revision):
        result = subprocess.run([sys.executable, str(args.source / 'scripts/training/training_control.py'),
            '--run', str(run), '--' + parameter, str(value), '--expected-revision', str(revision)],
            capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    while True:
        done = []
        for item, job, state in zip(entries, jobs, states):
            done.append(tick(job, state, time.time(), publish))
            atomic_json(Path(item['state']), state)
        if all(done):
            break
        remaining = [row['deadline'] - time.time() for state in states
                     for row in state['groups'].values() if row.get('phase') == 'running']
        time.sleep(max(.1, min(args.interval, min(remaining, default=args.interval))))


if __name__ == '__main__':
    main()
