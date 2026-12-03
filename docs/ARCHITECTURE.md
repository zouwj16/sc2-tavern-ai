# Architecture

![Training pipeline](assets/pipeline.en.png)

The repository has three layers that share one rule definition:

| Layer | Package | Purpose |
| --- | --- | --- |
| Reference rules | `sc2shop/native` | Hand-written Python implementation of the shop economy: 178 cards, their effects, 40 upgrades and 64 hero IDs. Readable, slow, used to check everything else. |
| GPU environment | `sc2shop/gpu` (`*.cu`, `*.cuh`, `runtime.py`, `tables.py`) | The same rules as CUDA kernels. Thousands of games live on the GPU; observations, masks and rewards never leave it. |
| Learning | `sc2shop/gpu` (`jax_training.py`, `rl_run.py`, `merged_distillation.py`, `search.py`) | JAX PPO, online multi-teacher distillation, evaluation and batched MCTS on top of the GPU environment. |

Around them: `sc2shop/launching` starts and supervises jobs, `sc2shop/rl` holds
the shared config protocol, evaluation contract and the training dashboard, and
`scripts/map_policy` exports a trained network into the map as Galaxy script.

## Game model

An episode is one player's shop phase for rounds 1–16 of SC2 Tavern map 1.3.5.16
(earlier released weights in `models/` were trained and evaluated on rounds 1–15):
gold income, the shop (8 slots) and hold area (6), the board (7), tavern tier,
rerolls and freezes, card upgrades and merges, discover/upgrade menus, hero
skills and expansion packs. Combat between players is not simulated; there is
no opponent. The measure of a board is **board power**, a hand-written estimate of
unit value including upgrades and buffs (`sc2shop/rl/evaluation_scoring.py`,
`sc2shop/native/scoring.py`).

Static tables (card stats, prices, unit values, pack contents) come from
`sc2shop/native/data/*.json`; every file is pinned by a `.sha256` next to it.
All behavior is code, not data: no map script is executed at training time.

## Reference rules (`sc2shop/native`)

- `state.py` – plain Python game state; `mechanics.py`, `events.py`, `pool.py` –
  shared operations.
- `cards.py`, `terran.py`, `protoss.py`, `zerg.py`, `primal.py`, `dark.py`,
  `champions.py`, `special.py` – card callbacks by family.
- `heroes.py`, `heroes_second.py` … `heroes_sixth.py`, `hero_archon.py`,
  `hero_zagara.py` – hero rules, grouped in the order they were added.
  `heroes.NAMES` fixes the 64 hero IDs; `SUPPORTED_NAMES` is the 63 enabled
  heroes (Zagara is reserved).
- `upgrades.py` – the 40 upgrade definitions.
- `structured_observation_v2.py` – the policy observation encoding.
- `rewards.py`, `scoring.py` and the `*_power.py` / `*_rewards.py` modules –
  training reward terms, kept separate from public evaluation scoring.

Run a random episode with `python -m sc2shop.native --seed 17 --random-episode`.

## GPU environment

`sc2shop/gpu/tables.py` compiles the static rule tables once; `runtime.py`
compiles the kernels with `nvcc` (`SC2_NVCC`, `SC2_CUDA_ARCH`) into a cache keyed
by source hash and architecture, then allocates all worlds in one device buffer.
`engine.cuh` drives a step; card, hero, menu and scoring logic live in the other
headers. Each step writes observations, action masks and rewards in place, which
the JAX learner reads through DLPack without copies.

Board entities retain the main template and up to four ordered effect roles.
Artanis's tenth-card conversion appends the reserved observation role 300
after the original effects and retains the Artanis Guard flag. The map
encoder and CUDA observer emit the same ID in the existing role slots.
This ID has no shop entry or executable card effect. The weight layout stays
compatible with existing checkpoints, which have not trained on this role ID.

Parity with the Python rules is tested at several levels: per-card and per-hero
transitions, menu cases, scoring cases and whole episodes
(`tests/test_gpu_*.py`, `scripts/benchmarks/gpu_*_reference.py`).

## Policy network

![Student network](assets/architecture.en.png)

`sc2shop/gpu/structured_policy.py` defines the network in PyTorch (for
checkpoints, export and tests) and as a pure JAX function (for training and
inference). Each card slot is one token:

- 1 global token: global features, hero and menu-purpose embeddings, expansion
  flags, plus encoders for typed hero state and pending card rewards;
- 14 shop/hold tokens, 7 board tokens (card state, unit mix, merged components),
  10 menu-option tokens.

A pre-LN Transformer (student: 2 layers, teachers: 3) mixes the 32 tokens; empty
slots are masked. The action head factorizes `log π(a) = log p(kind) + log p(a | kind)`
over 14 action kinds and 65 actions, scoring each action from the readout, the
token it targets and the global token. Illegal actions are masked.

`sc2shop/gpu/fused_attention.py` and `fused_norm.py` provide fused kernels for
the attention and layer norms used in training.

## PPO (`jax_training.py`, `rl_run.py`)

Synchronous on-policy PPO: the learner steps all worlds, collects a rollout,
updates and evaluates on the same GPU. Runs are time-budgeted
(`--hours`), checkpoint full state (model, Adam, RNG, worlds) regularly, and
can be stopped, resumed and extended (`scripts/continue.py`). Live controls
(learning rate, entropy, reward rules) are read at update boundaries
(`scripts/ops.py control`).

## Online distillation (`merged_distillation.py`, `distillation_*.py`)

Four frozen race teachers and a student play in the same GPU environment. A
router (`distillation_router.py`) picks, for every decision, the teacher with the
highest scaled value estimate; from round 8 the choice is locked for the rest of
that game, so one game follows one race plan. `router_calibration.py` chooses the
per-teacher value scales so that the teachers receive target shares of games over
all heroes (30/30/30/10% for T/P/Z/N). Rollouts alternate between games driven by the
routed teachers and games driven by the student (so the student also learns in
the states it reaches itself); in both, the routed teachers' action
distributions are the supervised targets, sampled from a GPU replay.

## Evaluation (`evaluation.py`, `sc2shop/rl/evaluation_*.py`)

Every model is scored on the same paired cases: seeds, a balanced hero draw and
expansion packs fixed per game. Evaluation always uses the map's formal card pool
and the permanent public scoring, never training-only reward changes. The
headline metrics are the objective J and the round-15 board power.

## Search (`search.py`, `search.cu`)

Batched stochastic PUCT on the GPU. Hypothetical transitions run on copies of
the worlds with an independent random stream (random shop draws are sampled
several times per expansion, `--chance`), so real games are never mutated; tree
statistics stay on the GPU and leaves are evaluated with the policy/value network
in JAX. `scripts/evaluate.py search` compares argmax play with search at several
budgets on paired games and reports quality and latency.

## Map deployment (`scripts/map_policy`)

The student is quantized to fixed point and its forward pass is generated as
Galaxy script (`scripts/map_policy/entity/*.galaxy.in`), with observation
encoding written against the map's own data structures. The weights go into a
separate data Mod. See [MAP_DEPLOYMENT.md](MAP_DEPLOYMENT.md).

## Jobs (`sc2shop/launching`)

`scripts/start.py` turns a request into an immutable runtime: it copies the
committed source into the run directory, reserves GPUs and CPU cores, and starts a
detached worker. A running job never sees later edits to the checkout. See
[TRAINING.md](TRAINING.md).

## Rule bundle and the Galaxy interpreter

`sc2shop/env.py` and `sc2shop/galaxy.py` can execute the map's own shop script
headlessly. They need the map-derived rule bundle in `sc2shop/rules/`, which is
not distributed; they are used to build and audit the static data and for the
integration tests. Training does not need them. See [RULE_DATA.md](RULE_DATA.md).
