import json
from pathlib import Path

import pytest

from sc2shop.rounds import score_weights


def test_custom_schedule_conserves_only_late_weight():
    old = list(range(1, 16))
    current = score_weights(old)
    assert current[:13] == old[:13]
    assert sum(current[13:]) == pytest.approx(sum(old[13:]))
    assert current[13:] == [29 / 3] * 3
    explicit = old + [7]
    assert score_weights(explicit) == explicit


@pytest.mark.parametrize('name', ['ppo', 'ppo_specialist', 'ppo_smoke', 'student_finetune'])
def test_training_profile_and_permanent_plan_agree(name):
    path = Path(__file__).resolve().parents[2] / 'configs' / 'training' / (name + '.json')
    profile = json.loads(path.read_text())
    weights = profile['config']['round_score_weights']
    assert weights == profile['initial_live_rules']['permanent']['round_score_weights']
    assert len(weights) == 16
    assert weights[13:] == pytest.approx([0.46 / 3] * 3)
