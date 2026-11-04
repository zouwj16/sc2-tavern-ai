"""Write a randomly initialized policy with the architecture of an existing checkpoint.

PPO jobs always start from a weights file. Use this to train from scratch with the
same network as a released model instead of starting from its trained weights:

    python scripts/init_policy.py --template models/teachers/T.pt --output models/random-teacher.pt --seed 0
    python scripts/start.py train --local --initialization models/random-teacher.pt

Only the architecture (and tensor shapes) of --template are used; none of its
weights are copied. Runs on CPU.
"""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def initialize(template, seed):
    import torch
    from sc2shop.gpu.structured_policy import make_policy
    architecture = dict(template['architecture'])
    kind = architecture['kind']
    if not kind.startswith('gpu-entity'):
        raise ValueError('Expected a GPU entity-policy checkpoint, got architecture kind '+repr(kind))
    shapes = {k: tuple(v.shape) for k, v in template['model'].items()}
    units = shapes['unit.weight'][0]
    torch.manual_seed(seed)
    model = make_policy(architecture['features'], units, architecture['width'], kind[4:],
                        architecture.get('token_width', 64), architecture.get('hero_count', 64),
                        ffn_width=architecture.get('ffn_width'), local_head_width=architecture.get('local_head_width'),
                        policy_units=units)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fresh = {k: tuple(v.shape) for k, v in state.items()}
    if fresh != shapes:
        differing = sorted(set(fresh.items()) ^ set(shapes.items()))
        raise ValueError('Rebuilt network does not match the template: '+repr(differing[:6]))
    architecture.pop('initialized_keys', None)
    architecture['parameters'] = sum(v.numel() for v in state.values())
    return dict(model=state, architecture=architecture, update=0, steps=0, initialization=dict(kind='random', seed=seed))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--template', type=Path, required=True, help='checkpoint whose architecture is reused')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    import torch
    if a.output.exists(): p.error('refusing to overwrite '+str(a.output))
    template = torch.load(a.template, map_location='cpu', weights_only=False)
    checkpoint = initialize(template, a.seed)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, a.output)
    digest = hashlib.sha256(a.output.read_bytes()).hexdigest()
    print(f"{a.output}: {checkpoint['architecture']['kind']}, {checkpoint['architecture']['parameters']:,} parameters, sha256 {digest}")


if __name__ == '__main__':
    main()
