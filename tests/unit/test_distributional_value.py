"""Unit tests for the 51-bin symlog-spaced distributional value head."""
import pytest
import torch

from sc2shop.gpu.model_labels import model_label
from sc2shop.gpu.structured_policy import (
    DIST_VALUE_BINS,
    DistributionalCritic,
    make_policy,
    symlog_bins,
    two_hot_probs,
)
from sc2shop.gpu.student_expansion import expand

KIND = 'entity-heromem-rewardids-roleids-rich-countdense-menuvocab-legacy-3'


def _build(architecture):
    return make_policy(
        1378, 244, 256, architecture['kind'][4:], 128, 64,
        ffn_width=architecture['ffn_width'], policy_units=244,
    )


def _source_and_inputs():
    torch.manual_seed(23)
    torch.set_num_threads(2)
    architecture = dict(kind='gpu-' + KIND, features=1378, width=256, token_width=128, hero_count=64, ffn_width=256)
    model = _build(architecture)
    features = torch.rand(4, 1378) * 0.1
    features[:, 1] = torch.log1p(torch.tensor([1.0, 15.0, 32.0, 63.0])) / 5.0
    features[:, 1074:1154] = 0.0
    templates = torch.zeros(4, 1019, dtype=torch.long)
    templates[:, :59] = torch.randint(1, 301, (4, 59))
    templates[:, 459:1004] = torch.randint(0, 3, (4, 545))
    units = torch.randint(0, 3, (4, 7 * 244 + 20))
    mask = torch.ones(4, 65, dtype=torch.bool)
    return model, dict(model=model.state_dict(), architecture=architecture), (features, templates, units, mask)


def test_symlog_bins_symmetry_and_two_hot_exact_expectation():
    bins = symlog_bins()
    assert bins.shape == (DIST_VALUE_BINS,)
    assert torch.all(bins[1:] > bins[:-1])
    assert float(bins[25]) == 0.0
    torch.testing.assert_close(bins, -bins.flip(0), atol=1e-5, rtol=1e-5)

    targets = torch.tensor([-500.0, float(bins[0]), -12.34, -0.5, 0.0, 0.25, 7.8, 15.6, 27.9, float(bins[-1]), 999.0])
    probs = two_hot_probs(targets, bins)
    assert probs.shape == (len(targets), DIST_VALUE_BINS)
    assert (probs >= 0).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(len(targets)), atol=1e-6, rtol=1e-6)
    expected = (probs * bins).sum(-1)
    torch.testing.assert_close(expected, targets.clamp(bins[0], bins[-1]), atol=1e-4, rtol=1e-5)


def test_expand_distributional_value_preserves_policy_and_trains_critic():
    base, saved, inputs = _source_and_inputs()
    expanded, receipt = expand(saved, distributional_value=True)
    assert '-distvalue-' in expanded['architecture']['kind']
    assert receipt['distributional_value'] is True
    assert '51分箱分布价值' in model_label(expanded['architecture'])

    new = _build(expanded['architecture'])
    new.load_state_dict(expanded['model'], strict=True)
    assert isinstance(new.critic, DistributionalCritic)
    assert 'critic.bins' in new.state_dict()
    assert 'critic.bins' not in dict(new.named_parameters())

    with torch.no_grad():
        base_logits, _ = base(*inputs)
        new_logits, new_value, value_logits = new(*inputs, return_value_logits=True)
        torch.testing.assert_close(new_logits, base_logits, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(new_value, torch.zeros_like(new_value), atol=1e-6, rtol=0)
        assert value_logits.shape == (4, DIST_VALUE_BINS)

    opt = torch.optim.Adam(new.critic.parameters(), lr=1e-3)
    targets = torch.tensor([-2.5, 5.0, 15.6, 28.0])
    for step in range(2):
        opt.zero_grad()
        _, _, value_logits = new(*inputs, return_value_logits=True)
        loss = -(two_hot_probs(targets, new.critic.bins) * value_logits.log_softmax(-1)).sum(-1).mean()
        loss.backward()
        if step == 0:
            assert new.critic.net[3].weight.grad.abs().sum() > 0
            opt.step()
        else:
            assert new.critic.net[0].weight.grad.abs().sum() > 0


def test_distributional_value_rejects_incompatible_critics():
    _, saved, _ = _source_and_inputs()
    with pytest.raises(ValueError):
        expand(saved, residual_value=True, distributional_value=True)
    res, _ = expand(saved, residual_value=True)
    with pytest.raises(ValueError):
        expand(res, distributional_value=True)


def test_launch_cli_parses_distributional_value_flag():
    import scripts.start as start_script
    args = start_script.parser().parse_args([
        'train', '--initialization', '/tmp/Z.pt', '--lane', 'Z', '--distributional-value',
    ])
    assert args.distributional_value is True
    assert 'distributional_value' in start_script.FLAGS
