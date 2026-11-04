# SC2 Tavern AI

[中文](README.md)

A reinforcement-learning AI for the shop phase of SC2 Tavern (星际酒馆), a
StarCraft II arcade map: a CUDA rule environment, JAX PPO, online multi-teacher
distillation, batched MCTS, and a Galaxy exporter that puts the trained network
into the map. The in-game computer players run the network themselves, with no
network connection or external process.

![Training pipeline](docs/assets/pipeline.en.png)

- **CUDA rule environment**: the shop, cards, upgrades, hero skills and discover
  menus run on the GPU, thousands of games at once; observations, action masks and
  rewards never leave GPU memory. A hand-written Python implementation
  (`sc2shop/native`) is the reference, checked per card, per hero and per game.
- **Training**: JAX PPO; four race teachers (T/P/Z/N) are distilled online into one
  student through a value router.
- **Search**: batched stochastic PUCT on the GPU, expanded on copies of the worlds
  so real games are never changed.
- **Map deployment**: the student is quantized to Q12 fixed point, its forward pass
  is generated as Galaxy script and its weights live in a separate data Mod; the
  same network provides difficulty levels 1–5.
- **Released models**: the student (512,940 parameters) and the four race teachers
  (711,180 each); see the [model card](docs/MODEL_CARD.md).

## Results

4,032 paired games (63 heroes × 64, formal card pool, argmax):

| Model | J | Round-15 power |
| --- | --- | --- |
| student | 143,548 | 166,020 |
| teacher T | 128,351 | 150,703 |
| teacher P | 138,054 | 157,558 |
| teacher Z | 150,255 | 180,507 |
| teacher N | 125,808 | 136,108 |

Power is a hand-written estimate of unit value. Combat is not simulated, so these
are not win rates. Difficulty levels, router calibration, search and throughput
are in [docs/RESULTS.md](docs/RESULTS.md).

![Difficulty levels](docs/assets/difficulty.en.png)

## Quick start

Requires Linux, an NVIDIA GPU, CUDA 12.8 with `nvcc`, and Python 3.10.

```bash
python3.10 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --target envs/gpu-jax -r requirements-gpu-jax.txt
python -m pip install --no-deps -e .
python scripts/check_installation.py
sha256sum -c models/SHA256SUMS
```

Play one game with the Python reference rules (no GPU needed):

```bash
python -m sc2shop.native --seed 17 --random-episode
```

Evaluate the student, start a PPO fine-tune, run online distillation:

```bash
python scripts/evaluate.py checkpoint --root . --checkpoint models/student.pt --output runs/eval-student
python scripts/start.py train --local --initialization models/student.pt \
    --profile configs/training/ppo_smoke.json --hours 0.1
python scripts/start.py distill --local --distill-config configs/training/distill.json --hours 1
```

Jobs run **committed** code only: the launcher copies the committed state into the
run directory and executes that copy. See the [training guide](docs/TRAINING.md).

## Heroes

The hero vocabulary has 64 fixed IDs (`sc2shop.native.heroes.NAMES`), of which 63
are enabled (`SUPPORTED_NAMES`). Zagara has a reserved ID and embedding row but is
not enabled yet.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | code layout, rule environment, network, PPO, distillation, search |
| [docs/TRAINING.md](docs/TRAINING.md) | install, training, distillation, evaluation, dashboard, tests |
| [docs/RESULTS.md](docs/RESULTS.md) | evaluation protocol and every measured number |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | released weights, how they were trained, limitations |
| [docs/MAP_DEPLOYMENT.md](docs/MAP_DEPLOYMENT.md) | exporting a model into the map |
| [docs/RULE_DATA.md](docs/RULE_DATA.md) | where the rule data comes from and how to rebuild it |

## What is and is not included

Included: all training, evaluation, search and map-export code, the static rule
tables derived from map version 1.3.5.16 (`sc2shop/native/data`), and the five
weight files in `models/`.

Not included: the map file or script and data extracted from it, Blizzard game
files, offline dataset distillation, and single-hero specialist models. Tools that
need the raw rule data (rebuilding rules, integration tests, map export) require
you to build it from your own copy of the map and game; see
[docs/RULE_DATA.md](docs/RULE_DATA.md).

This project is not affiliated with Blizzard Entertainment or the authors of SC2
Tavern. See [NOTICE.md](NOTICE.md).

## License

Code and weights are released under the [MIT license](LICENSE). It does not cover
third-party game content; see [NOTICE.md](NOTICE.md).
