"""CUDA evaluation entry: python scripts/evaluate.py checkpoint|difficulty|calibrate-router|search [options].

checkpoint        full evaluation of PPO/distillation run checkpoints (default best.pt)
difficulty        paired levels 1..5 using the deployed difficulty sampling rules
calibrate-router  search and confirm the four base-teacher value coefficients
search            paired argmax vs. CUDA MCTS / one-step search: quality and latency

All paths are host paths. On a Windows machine with ``remote`` configured in
configs/launch/defaults.json the command uploads committed HEAD and runs there.
"""
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COMMANDS = {
    'checkpoint': 'scripts.evaluate_checkpoint',
    'difficulty': 'scripts.evaluate_difficulty',
    'calibrate-router': 'scripts.calibrate_router',
    'search': 'scripts.benchmarks.benchmark_cuda_search',
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(__doc__, file=sys.stderr); return 2
    command, local = argv[0], '--local' in argv
    rest = [a for a in argv[1:] if a not in ('--local', '--remote')]
    if os.name == 'nt' and not local:
        from start import upload, remote_command
        from sc2shop.launching.jobs import read
        from sc2shop.launching.settings import load_defaults
        data_root = rest[rest.index('--root')+1] if '--root' in rest else None
        defaults = load_defaults(ROOT, data_root); host = defaults.get('remote')
        if not host:
            print('No remote host in configs/launch/defaults.json; run on a Linux CUDA host.', file=sys.stderr); return 2
        data_root = data_root or host.get('root') or defaults['root']
        if '--root' not in rest: rest += ['--root', data_root]
        staged = upload(host, data_root, uuid.uuid4().hex, ())
        return subprocess.call(remote_command(host, [host['python'], staged+'/scripts/evaluate.py', command, '--local', *rest]))
    if not os.environ.get('SC2_EVALUATE_JAX_ENVIRONMENT'):
        # cuDNN preload and library paths only take effect at process start.
        from sc2shop.launching.gpu import jax_environment
        from sc2shop.launching.jobs import read
        from sc2shop.launching.settings import load_defaults
        root = rest[rest.index('--root')+1] if '--root' in rest else load_defaults(ROOT)['root']
        environment = dict(jax_environment(root, ROOT), SC2_EVALUATE_JAX_ENVIRONMENT='1')
        os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), command, '--local', *rest], environment)
    import importlib
    sys.argv = [command, *rest]
    return importlib.import_module(COMMANDS[command]).main()


if __name__ == '__main__': sys.exit(main())
