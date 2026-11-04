import math
from pathlib import Path

import torch

from sc2shop.galaxy import Program, VM
from sc2shop.gpu.difficulty import DifficultySampler
from scripts.map_policy.v4.adapters.source import function_body


def test_sampler_matches_released_galaxy_selection(tmp_path):
    source = Path('scripts/map_policy/v4/difficulty_runtime.galaxy').read_text('utf8')
    header = '''bool[88] n4_mask; fixed[88] n4_logits;
int[17] n4_difficultyChanges; int[17] n4_difficultyRound;
fixed gv_SC2NNDifficultyStrength;
int gv_SC2NNDifficultyFirstRound=3;int gv_SC2NNDifficultyMaxChanges=12;
int gv_SC2NNDifficultyCandidates=12;fixed gv_SC2NNDifficultyLogFloor=-13.0;
fixed gv_SC2NNDifficultyTemperature=80.0;
'''
    code = header + '\n'.join(function_body(source, f)[2] for f in
        ('N4DifficultyDevelopment', 'N4DifficultySelect'))
    path = tmp_path/'selection.galaxy'
    path.write_text(code)
    generator = torch.Generator().manual_seed(192)
    for level in range(1, 6):
        vm = VM(Program(path), None)
        vm.globals['gv_SC2NNDifficultyStrength'] = (level-1)/4
        state = [1170]
        def random_draw(_):
            state[0] = state[0]*16807 % 2147483647
            return (state[0] % 65536)/65536
        vm.overrides.update(N4Exp=math.exp, N4DifficultyRandom=random_draw)
        sampler = DifficultySampler(1, level, 'cpu')
        for step in range(60):
            round_number = 2 + step//20
            logits = torch.randn(1, 88, generator=generator)*5
            mask = torch.rand(1, 88, generator=generator) > .4
            # Frequent developmental decisions plus protected ordinary actions.
            logits[:, 1:20] += 15
            mask[:, 1] = True
            logits = logits.masked_fill(~mask, -1e9)
            if step % 13 == 0:logits[:, 0] = 100; mask[:, 0] = True
            if step % 17 == 0:logits[:, 1:5] = 90; mask[:, 1:5] = True
            for i in range(88):
                vm.globals['n4_logits'][i] = float(logits[0, i])
                vm.globals['n4_mask'][i] = bool(mask[0, i])
            best = int(logits.argmax(-1).item())
            expected = vm.call('N4DifficultySelect', 1, best, round_number)
            if expected != best:vm.globals['n4_difficultyChanges'][1] += 1
            actual = sampler.select(logits, mask, torch.tensor([round_number]), torch.tensor([False]))
            assert actual.item() == expected
            assert sampler.rng.item() == state[0]
            if level < 5:
                assert sampler.changes.item() == vm.globals['n4_difficultyChanges'][1]


def test_no_draw_when_no_alternative_or_done():
    sampler = DifficultySampler(2, 1, 'cpu')
    logits = torch.zeros(2, 88);logits[:, 1] = 2
    mask = torch.zeros(2, 88, dtype=torch.bool);mask[:, 1] = True;mask[1, 2] = True
    original = sampler.rng.clone()
    assert sampler.select(logits, mask, torch.tensor([3, 3]), torch.tensor([False, True])).tolist() == [1, 1]
    assert torch.equal(sampler.rng, original)
