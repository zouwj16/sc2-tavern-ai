"""Unified operations entry for live control, the local dashboard and map release.

Thin dispatcher: each subcommand invokes the existing implementation. It does
not replace their validation or change training state on its own.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    ('control', 'rules'): ROOT / 'scripts/training/live_rules.py',
    ('control', 'parameter'): ROOT / 'scripts/training/training_control.py',
    ('control', 'schedule'): ROOT / 'scripts/training/hot_parameter_schedules.py',
    ('control', 'sampling'): ROOT / 'scripts/training/distillation_sampling_control.py',
    ('dashboard', 'serve'): 'sc2shop.rl.dashboard',
    ('dashboard', 'deploy'): ROOT / 'scripts/monitoring/dashboard_service.py',
    ('dashboard', 'tunnel'): ROOT / 'scripts/monitoring/dashboard_service.py',
    ('release', 'entity'): ROOT / 'scripts/release/entity_map.py',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('control', 'dashboard', 'release'))
    parser.add_argument('action')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    a = parser.parse_args()
    script = COMMANDS.get((a.group, a.action))
    if script is None:
        valid = ', '.join(f'{g} {x}' for g, x in COMMANDS if g == a.group)
        raise SystemExit(f'unknown {a.group} action; choose: {valid}')
    forwarded = a.args[1:] if a.args[:1] == ['--'] else a.args
    if a.group == 'dashboard' and a.action in ('deploy', 'tunnel'):
        forwarded = [a.action, *forwarded]
    target = ['-m', script] if isinstance(script, str) else [str(script)]
    raise SystemExit(subprocess.call([sys.executable, *target, *forwarded], cwd=ROOT))


if __name__ == '__main__':
    main()
