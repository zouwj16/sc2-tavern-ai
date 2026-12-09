"""Unit tests for GPU Online PUCT ExIt target construction, replay, and CLI."""
import torch

from sc2shop.gpu.model_labels import rl_label
from sc2shop.gpu.online_exit import ExitReplay, improved_policy_from_search


class _DummyEnv:
    def __init__(self):
        self.batch = 4
        self.state = torch.zeros(self.batch, 16, dtype=torch.uint8)
        self.observation = (
            torch.zeros(self.batch, 8, dtype=torch.float16),
            torch.zeros(self.batch, 4, dtype=torch.int32),
            torch.zeros(self.batch, 4, dtype=torch.int32),
            torch.ones(self.batch, 65, dtype=torch.bool),
        )


def test_improved_policy_monotonic_shrinkage_and_ties():
    mask = torch.zeros(3, 65, dtype=torch.bool)
    mask[:, :4] = True
    logits = torch.full((3, 65), -1e9)
    logits[:, :4] = torch.tensor([1.0, 0.5, 0.0, -0.5])
    root_value = torch.tensor([10.0, 10.0, 10.0])

    visits = torch.zeros(3, 65, dtype=torch.int32)
    total = torch.zeros(3, 65, dtype=torch.float32)

    # Row 0: action 1 clearly beats action 0 (Q=10.5 vs Q=10.0, many visits)
    visits[0, 0], total[0, 0] = 48, 48 * 10.0
    visits[0, 1], total[0, 1] = 80, 80 * 10.5
    # Row 1: exact tie -> target must match prior
    visits[1, 0], total[1, 0] = 64, 64 * 10.0
    visits[1, 1], total[1, 1] = 64, 64 * 10.0
    # Row 2: too few visits -> invalid
    visits[2, 0], total[2, 0] = 4, 4 * 10.0

    probs, valid, stats = improved_policy_from_search(logits, mask, visits, total, root_value)
    prior = logits.masked_fill(~mask, -1e9).softmax(-1)

    assert valid.tolist() == [True, True, False]
    assert stats['valid_roots'] == 2
    assert stats['disagree_rate'] == 0.5
    assert abs(stats['q_gain'] - 0.25) < 1e-5
    # Row 0 shifts strongly toward action 1, stays zero on illegal actions, sums to 1
    assert probs[0, 1] > prior[0, 1]
    assert probs[0, 0] < prior[0, 0]
    assert probs[:, 4:].abs().sum() == 0
    torch.testing.assert_close(probs.sum(-1), torch.ones(3), atol=1e-6, rtol=1e-6)
    # Row 1 tie collapses exactly to prior
    torch.testing.assert_close(probs[1], prior[1], atol=1e-6, rtol=1e-6)

    # Shrinkage check: 1 visit gets much smaller boost than 64 visits at identical Q gap
    v_small = torch.zeros(1, 65, dtype=torch.int32)
    t_small = torch.zeros(1, 65, dtype=torch.float32)
    v_small[0, 0], t_small[0, 0] = 64, 64 * 10.0
    v_small[0, 1], t_small[0, 1] = 1, 1 * 10.5
    p_small, _, _ = improved_policy_from_search(logits[:1], mask[:1], v_small, t_small, root_value[:1])
    assert p_small[0, 1] < probs[0, 1]


def test_exit_replay_ring_wraparound():
    env = _DummyEnv()
    replay = ExitReplay(env, capacity=6)
    for step in range(3):
        obs = tuple(torch.full((4, *x.shape[1:]), step + 1, dtype=x.dtype) for x in replay.obs)
        targets = torch.full((4, 65), float(step + 1))
        replay.append(obs, targets)
    assert replay.size == 6
    assert replay.cursor == 0
    # step 1 -> [0..3], step 2 -> [4,5,0,1], step 3 -> [2..5]
    assert replay.targets[:, 0].tolist() == [2.0, 2.0, 3.0, 3.0, 3.0, 3.0]


def test_online_exit_cli_and_label():
    import scripts.start as start_script
    args = start_script.parser().parse_args([
        'train', '--initialization', '/tmp/Z.pt', '--lane', 'Z',
        '--online-exit', '--exit-interval', '2', '--exit-lr-scale', '0.2', '--exit-beta', '3.5',
    ])
    assert args.online_exit is True
    assert args.exit_interval == 2
    assert args.exit_lr_scale == 0.2
    assert args.exit_beta == 3.5
    label = rl_label({'kind': 'gpu-entity-legacy-3'}, {'entropy': 0.04, 'hierarchical_entropy': True},
                     online_exit={'parallel': 4, 'simulations': 32})
    assert '在线PUCT-ExIt(4x32)' in label
