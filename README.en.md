# SC2 Tavern AI

[中文](README.md) · [Technical Report (EN)](docs/TECHNICAL_REPORT.md) · [中文技术报告](docs/TECHNICAL_REPORT.zh.md)

A reinforcement-learning AI for the shop phase of **SC2 Tavern** (星际酒馆), a *StarCraft II* arcade auto-battler map: a **GPU-native CUDA rule environment**, **JAX PPO**, two-axis **online multi-teacher distillation**, **batched GPU MCTS**, and a **Galaxy script exporter** that runs the trained network completely offline inside *StarCraft II* with no external process or API calls.

![Training and deployment pipeline](docs/assets/pipeline.en.png)

- **CUDA rule environment**: 31 CUDA C++ files (2,832 LOC) implement the full shop economy, 178 card templates, 40 upgrades, 63 enabled heroes (64 IDs), and dynamic menus across **32,768 parallel worlds in VRAM**. Paired with a zero-copy DLPack JAX PPO learner, a single RTX 5090 achieves **404k env steps/s end-to-end** (learner included) and **1.24M steps/s** during rollout—over **100× faster** than our earlier Python CPU pipeline. A hand-written Python engine (`sc2shop/native`) serves as the parity oracle.
- **Training & online distillation**: JAX PPO (BF16 residual stream, recompute-P fused 32-token attention, streaming microbatch gradients); four race teachers (`T / P / Z / N`) and optional single-hero specialists are merged online via a calibrated value router into a single student.
- **Batched GPU search**: VRAM-resident stochastic PUCT (MCTS) operating on copied worlds without mutating real games; +2.2%–+3.2% verified net-objective gain across 6,144 paired games.
- **In-game Galaxy deployment**: The student is quantized to Q12 fixed point, its forward pass is generated as native StarCraft II Galaxy script, and weights live in an independent data Mod; one network serves difficulty levels 1–5.
- **Released weights**: Deployed student (512,940 params) and four race teachers (711,180 params each); see the [model card](docs/MODEL_CARD.md).

![CUDA rule environment throughput](docs/assets/cuda_throughput.en.png)

## Results

4,032 paired games (historical v1.0.0 15-round baseline measured 2026-11-04, 63 heroes × 64, formal card pool, permanent scoring, argmax; current code defaults to 16 rounds, see [docs/RESULTS.md](docs/RESULTS.md)):

| Model | Parameters | Objective J | Round-15 power |
| --- | ---: | ---: | ---: |
| student (deployed, 2L) | 512,940 | 143,548 | 166,020 |
| teacher T (Terran, 3L) | 711,180 | 128,351 | 150,703 |
| teacher P (Protoss, 3L) | 711,180 | 138,054 | 157,558 |
| teacher Z (Zerg, 3L) | 711,180 | 150,255 | 180,507 |
| teacher N (Neutral, 3L) | 711,180 | 125,808 | 136,108 |

Board power is a hand-written unit-value proxy; combat is not simulated, so these numbers are **not win rates**. Full throughput benchmarks, distillation ablations, 6,144-game MCTS results, and difficulty curves are in the [Technical Report](docs/TECHNICAL_REPORT.md) and [docs/RESULTS.md](docs/RESULTS.md).

![Difficulty levels](docs/assets/difficulty.en.png)

## Quick start

Requires Linux x86_64, an NVIDIA GPU, CUDA 12.8 with `nvcc`, and Python 3.10.

```bash
python3.10 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --target envs/gpu-jax -r requirements-gpu-jax.txt
python -m pip install --no-deps -e .
python scripts/check_installation.py
(cd models && sha256sum -c SHA256SUMS)
```

Run one episode with the Python reference rules (no GPU needed):

```bash
python -m sc2shop.native --seed 17 --random-episode
```

Evaluate the student, run a PPO smoke test, or launch online distillation:

```bash
python scripts/evaluate.py checkpoint --root . --checkpoint models/student.pt --output runs/eval-student
python scripts/start.py train --local --initialization models/student.pt \
    --profile configs/training/ppo_smoke.json --hours 0.1
python scripts/start.py distill --local --hours 1
```

Jobs execute **committed** code only: the launcher copies the committed Git tree into an immutable run directory before starting. See [docs/TRAINING.md](docs/TRAINING.md).

## Heroes

The hero vocabulary has 64 fixed IDs (`sc2shop.native.heroes.NAMES`), of which 63 are enabled (`SUPPORTED_NAMES`). Zagara has a reserved ID and embedding row and is not enabled yet.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) | Full technical report (framework, CUDA env, reward design, multi-teacher & distillation, MCTS, deployment) |
| [docs/TECHNICAL_REPORT.zh.md](docs/TECHNICAL_REPORT.zh.md) | 完整中文技术报告 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | code layout, rule environment, network, PPO, distillation, search |
| [docs/TRAINING.md](docs/TRAINING.md) | install, training, distillation, evaluation, dashboard, tests |
| [docs/RESULTS.md](docs/RESULTS.md) | evaluation protocol, released models, throughput, and MCTS tables |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | released weights, how they were trained, limitations |
| [docs/MAP_DEPLOYMENT.md](docs/MAP_DEPLOYMENT.md) | exporting a model into StarCraft II as Galaxy script |
| [docs/RULE_DATA.md](docs/RULE_DATA.md) | where the rule data comes from and how to rebuild it |

## What is and is not included

- **Included**: all training, distillation, evaluation, GPU MCTS, and map-export code; static rule tables exported from map v1.3.5.16 (`sc2shop/native/data`); and the five weight files in `models/`.
- **Not included**: the `.SC2Map` file or extracted map scripts/XML, Blizzard game files or art assets, offline dataset distillation, and single-hero specialist checkpoints. Tools requiring the raw rule bundle (rebuilding rules, integration tests, map export) require your own copy of the map and game; see [docs/RULE_DATA.md](docs/RULE_DATA.md).

This project is not affiliated with Blizzard Entertainment or the authors of SC2 Tavern. See [NOTICE.md](NOTICE.md).

## License

Code and released weights are licensed under the [MIT license](LICENSE). It does not cover third-party game content; see [NOTICE.md](NOTICE.md).
