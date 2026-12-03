# Results

All numbers on this page were measured on 2026-11-04 with the released files in
`models/` and the code in this repository, on single RTX 5090 GPUs.

## Evaluation protocol

`scripts/evaluate.py checkpoint` plays every model on the same paired cases:

- 63 supported heroes × 64 games = 4,032 games per model;
- seeds, hero assignment and expansion packs are fixed per game, so every model
  sees exactly the same games;
- the map's formal card pool and the permanent public scoring, never
  training-only reward changes;
- argmax actions.

Two metrics are reported:

- **J** (`objective` in the evaluator output): board power summed over shop rounds
  with the evaluation's round weights;
- **P15**: board power after round 15.

Board power is a hand-written estimate of unit value including upgrades and buffs.
No combat is simulated, so neither metric is a win rate.

## Released models (historical v1.0.0 15-round baseline)

The table below was measured on **2026-11-04** under the v1.0.0 **15-round**
evaluation protocol (`--rounds 15`). Current `scripts/evaluate.py checkpoint`
defaults to 16 rounds and updated reward rules (`docs/LOCAL_DEPLOYMENT.md`), so
running the command on current `HEAD` produces 16-round numbers rather than
reproducing the historical v1.0.0 table verbatim:

```bash
python scripts/evaluate.py checkpoint --root . --seed 1 --rounds 15 --output runs/eval-models \
    --checkpoint models/student.pt --checkpoint models/teachers/T.pt \
    --checkpoint models/teachers/P.pt --checkpoint models/teachers/Z.pt \
    --checkpoint models/teachers/N.pt
```

| Model | Parameters | J | P15 |
| --- | --- | --- | --- |
| student | 512,940 | 143,548 | 166,020 |
| teacher T | 711,180 | 128,351 | 150,703 |
| teacher P | 711,180 | 138,054 | 157,558 |
| teacher Z | 711,180 | 150,255 | 180,507 |
| teacher N | 711,180 | 125,808 | 136,108 |

Each teacher was trained to build around one card race. Averaged over all
heroes, the Zerg teacher scores higher than the student. The student is the one network that covers
every hero and fits the map's compute budget. Per-hero numbers are in the JSON
written for each checkpoint.

## Difficulty levels

```bash
python scripts/evaluate.py difficulty --root . --checkpoint models/student.pt \
    --seed 20261029 --output runs/difficulty
```

These numbers use the settings deployed in the map
(`configs/deployment/difficulty_settings.json`): from round 3, each development
action is replaced, with probability 1 − strength, by a sample from the 12 best
actions at temperature 80, at most 12 times per round. Strength is
(level − 1) / 4.

![Difficulty levels](assets/difficulty.en.png)

| Level | J | P15 | P15 / level 5 | Replaced actions per game |
| --- | --- | --- | --- | --- |
| 1 | 81,122 | 84,526 | 50.9% | 38.4 |
| 2 | 97,385 | 106,135 | 63.9% | 28.9 |
| 3 | 113,904 | 127,583 | 76.8% | 18.8 |
| 4 | 127,658 | 145,251 | 87.4% | 9.9 |
| 5 | 143,681 | 166,173 | 100% | 0 |

The standard errors are about 400 for J and about 500 for P15. Level 5 matches the
argmax evaluation above, up to the different seed.

## Router calibration

```bash
python scripts/evaluate.py calibrate-router --root . \
    --output runs/router-calibration
```

The following table records the historical 10% neutral calibration. The command
now uses the single current distillation recipe (7.5% target, 7%–8% confirmation).

| Teacher | T | P | Z | N |
| --- | --- | --- | --- | --- |
| Value scale | 1.0 | 0.9305 | 0.8632 | 0.9538 |
| Share of games (target) | 29.3% (30%) | 30.7% (30%) | 30.7% (30%) | 9.4% (10%) |

## Search (smoke test)

```bash
python scripts/evaluate.py search --root . --checkpoint models/student.pt \
    --budgets 0,32 --parallel 4 --batch 48 --output runs/search
```

PUCT with depth 4, 2 chance samples per expansion, top-5 actions, 4 parallel
simulations, on 48 paired games:

| Budget | P15 (mean ± s.e.) | Latency per batched decision |
| --- | --- | --- |
| 0 (argmax) | 164,595 ± 3,917 | 0.9 ms |
| 32 simulations | 171,954 ± 4,673 | 84 ms |

The paired difference is +7,359 ± 5,722 and search won 23 of 48 games, so it is
**not** statistically significant. This run only checks that search works end to
end; it is not evidence that search improves play. Larger runs need more games
(`--chunks`).

## Throughput

Measured on single NVIDIA RTX 5090 GPUs (end-to-end PPO including environment stepping, observation generation, policy inference, and optimizer updates):

| Configuration | Envs | Model | End-to-end (steps/s) | Rollout-only (steps/s) |
| --- | ---: | --- | ---: | ---: |
| Legacy Python CPU env + PyTorch | 512 | 1.64M (GRU) | 3,848 | — |
| CUDA + JAX PPO (`ppo_smoke.json`, 4,096 envs) | 4,096 | 513k (student) | 230–257k | — |
| CUDA + JAX PPO (fused attn + streaming grad, 2h) | 32,768 | 711k (3L) | 278,296 | — |
| CUDA + JAX PPO (Wave-2 BF16 + recompute-P, 2h) | 32,768 | 711k (3L) | 403,949 | 1,237,609 |
| CUDA + JAX PPO (Wave-2, 4L + FiLM + resvalue) | 32,768 | 1.52M (4L) | 342,745 | 1,254,542 |

The first job on a machine also compiles the CUDA kernels and the JAX programs. Full paired MCTS results (6,144 games) and 24-run distillation ablations are reported in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

## PPO smoke runs

`configs/training/ppo_smoke.json` for 0.1 hours (about 6 minutes):

| Initialization | J at the end of the run |
| --- | --- |
| `models/student.pt` | about 146.7k |
| random weights (`scripts/init_policy.py`) | about 53k |

These runs show that training starts and stays stable. They are not training
results.
