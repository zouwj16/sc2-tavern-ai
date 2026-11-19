import math

import pytest
import torch

from scripts.evaluate_checkpoint import cap_observation_round


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_round_cap_changes_only_late_round_network_feature(dtype):
    rounds = torch.tensor([1, 14, 15, 16], dtype=torch.float32)
    features = torch.arange(4 * 12, dtype=dtype).reshape(4, 12)
    features[:, 0] = (torch.log1p(rounds) * .2).to(dtype)
    original = features.clone()
    templates = torch.ones((4, 5), dtype=torch.int32)
    units = torch.ones((4, 7), dtype=torch.int16)
    mask = torch.tensor([[True, False]] * 4)
    observation = (features, templates, units, mask)

    capped = cap_observation_round(observation, 15)

    assert torch.equal(features, original)
    assert torch.equal(capped[0][:3], original[:3])
    assert torch.equal(capped[0][:, 1:], original[:, 1:])
    assert capped[0][3, 0] == torch.tensor(math.log1p(15) * .2, dtype=dtype)
    assert all(left is right for left, right in zip(capped[1:], observation[1:]))
