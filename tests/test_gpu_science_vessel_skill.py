from pathlib import Path
import tempfile
import unittest

import torch

from sc2shop.native.heroes import NAMES


def check_science_vessel_skill(tmp_path):
    from sc2shop.gpu.diagnostics import Inspector
    from sc2shop.gpu.runtime import DeviceStorage

    science = NAMES.index('科学球') + 1
    ghost = NAMES.index('幽灵') + 1
    training = DeviceStorage(4, tmp_path, training=True)
    evaluation = DeviceStorage(4, tmp_path)
    training.reset(torch.arange(4, device='cuda'),
                   torch.tensor([science, science, ghost, science], device='cuda', dtype=torch.int32),
                   torch.full((4,), 8190, device='cuda', dtype=torch.int32))
    inspector = Inspector(training, tmp_path)
    layout = inspector.layout['World']
    training_words = training.state.view(torch.int32)
    training_words[:, layout['round'] // 4] = torch.tensor([1, 8, 8, 9], device='cuda')
    evaluation.state.copy_(training.state)

    evaluation_observation = evaluation.observe()
    training_observation = training.observe()
    hero_skill = 64
    assert evaluation_observation[3][:, hero_skill].tolist() == [True, True, True, True]
    expected = evaluation_observation[3].clone()
    expected[:2, hero_skill] = False
    assert torch.equal(training_observation[3], expected)
    assert all(torch.equal(a, b) for a, b in zip(training_observation[:3], evaluation_observation[:3]))

    # Direct transition requests cannot spend the skill before it opens.
    actions = torch.full((4,), hero_skill, device='cuda', dtype=torch.int64)
    for env in (training, evaluation):
        env.advance(actions, env.rewards, env.dones)
    science_uses = layout['hero_state'] // 4 + training.metadata.hero_fields['science_uses']
    assert training_words[:, science_uses].tolist() == [2, 2, 0, 1]
    assert evaluation.state.view(torch.int32)[:, science_uses].tolist() == [1, 1, 0, 1]

    # Ending round eight unlocks the action for the same world.
    training.advance(torch.zeros_like(actions), training.rewards, training.dones)
    assert training_words[1, layout['round'] // 4].item() == 9
    assert training.observe()[3][1, hero_skill].item()


class ScienceVesselTrainingSkillTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA kernels require a GPU')
    def test_science_vessel_skill_opens_in_round_nine_only_for_training(self):
        with tempfile.TemporaryDirectory() as directory:
            check_science_vessel_skill(Path(directory))


if __name__ == '__main__':
    unittest.main()
