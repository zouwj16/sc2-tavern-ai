# Model card

Five policy checkpoints are released in [`models/`](../models): one student and
the four race teachers it was distilled from. Specialist single-hero teachers used
during development are not released.

| File | Role | Parameters | Layers × FFN | Hero rows | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `models/student.pt` | deployed student | 512,940 | 2 × 128 | 65 (64 IDs) | `5195e68533322f123e42113e5b5d96817353d998fde8ea1bd6dbd075390a321e` |
| `models/teachers/T.pt` | Terran-card teacher | 711,180 | 3 × 256 | 64 (63 IDs) | `a01320f2c6d21ab4e28fcac121541af43e84752929bbe302ae5fd1dce442372a` |
| `models/teachers/P.pt` | Protoss-card teacher | 711,180 | 3 × 256 | 64 (63 IDs) | `577b4029204e16c9f655fcabbc596a3b7287053cc72211f1283787c9525d9254` |
| `models/teachers/Z.pt` | Zerg-card teacher | 711,180 | 3 × 256 | 64 (63 IDs) | `ae90f681cbe4a6329a858a73917171b3dfe7fc4cd3fd263ced0a25b02296dc3b` |
| `models/teachers/N.pt` | neutral-card teacher | 711,180 | 3 × 256 | 64 (63 IDs) | `e208f93aa1c2d128e853cd3995fcce78dee372c9b725a981c7bf92ef041cf88c` |

`models/SHA256SUMS` lists the same digests (`(cd models && sha256sum -c SHA256SUMS)`).

## What the models do

The policies play the shop phase of the SC2 Tavern (星际酒馆) arcade map for one
player: buying, holding, selling, upgrading and positioning cards, rerolling,
tiering up, using the hero skill and answering discover/upgrade menus, for shop
rounds 1–15. They do not control combat and do not model opponents.

- Input: the structured observation produced by `sc2shop.gpu` (encoding
  `rich-countdense-menu-roles-rewards-heroes63`), one token per card slot.
- Output: logits over 65 actions grouped into 14 action kinds; illegal actions
  are masked. A value head is used only in training.
- Network: see [ARCHITECTURE.md](ARCHITECTURE.md#policy-network) and the
  [figure](assets/architecture.en.png).

## Heroes

The hero vocabulary has 64 IDs in the fixed order of `sc2shop.native.heroes.NAMES`.
Zagara (扎加拉) has an ID and an embedding row but is not enabled yet; the models
are trained and evaluated on the other 63 heroes (`SUPPORTED_NAMES`).

The teachers were trained before Zagara's ID existed and have one embedding row
fewer. When a teacher is used to start a new job, `prepare_hero_slots` appends a
zero row for Zagara and leaves every other tensor unchanged.

## Training

1. Four teachers were trained with PPO in the CUDA environment on all supported
   heroes, each specialized in compositions built on one card race (Terran,
   Protoss, Zerg, neutral). Specialization used training-only reward multipliers
   per card race (`card_race_multipliers` in the live rules); evaluation never
   applies them. The checkpoint metadata records 3.4–4.1 billion environment
   steps per teacher.
2. A router was calibrated over the teachers' value estimates
   (the historical `router_calibration.json`, now consolidated into `distill.json`), and the student was distilled
   online from the routed teachers inside the GPU environment
   (`configs/training/distill.json`).
3. The released student is a checkpoint of that distillation run, chosen over
   a second candidate by a paired evaluation of 4,096 games (the difference was
   not statistically significant). It was not fine-tuned with PPO afterwards;
   `configs/training/student_finetune.json` is provided for doing so.

Reward is board power over rounds 1–15, a hand-written estimate of unit value
with upgrades and buffs (`sc2shop/rl/evaluation_scoring.py`). No combat is
simulated, so the reward is a proxy for winning, not a win rate.

## Evaluation (historical v1.0.0 15-round baseline)

Measured on **2026-11-04** under the v1.0.0 15-round protocol: formal card pool,
permanent scoring, argmax actions, 4,032 paired games (63 heroes × 64; same
seeds, heroes and expansion packs for every model). Note that current
`scripts/evaluate.py checkpoint` defaults to 16 rounds (`--rounds 15` selects a
15-round episode):

```bash
python scripts/evaluate.py checkpoint --root . --seed 1 --rounds 15 \
    --checkpoint models/student.pt --output runs/eval-student
```

| Model | Objective J | Round-15 power |
| --- | --- | --- |
| student | 143,548 | 166,020 |
| teacher T | 128,351 | 150,703 |
| teacher P | 138,054 | 157,558 |
| teacher Z | 150,255 | 180,507 |
| teacher N | 125,808 | 136,108 |

On this all-hero average the Zerg teacher scores higher than the student; the
student is a single smaller network that covers every hero and card race and is
the model that fits the map's in-game compute budget. Per-hero results are in the
per-checkpoint JSON written by the evaluator.

Difficulty levels of the deployed student (same evaluator,
`configs/deployment/difficulty_settings.json`, seed 20261029):

| Level | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Round-15 power | 84,526 | 106,135 | 127,583 | 145,251 | 166,173 |
| Share of level 5 | 50.9% | 63.9% | 76.8% | 87.4% | 100% |

Standard errors are about 500 for round-15 power. See [RESULTS.md](RESULTS.md)
for the full protocol and reproduction commands.

## Limitations

- Trained against the rules of map version 1.3.5.16 as encoded in
  `sc2shop/native/data`; later map changes can make the policy wrong without
  any error.
- Board power is a proxy. Strong board power usually wins, but the models have
  never seen a combat result.
- The in-game version runs in Galaxy fixed-point arithmetic. Its decisions can
  differ slightly from the float evaluation above.
- Zagara is not supported.

## License

The weights are released under the repository's MIT license. They were trained
on rule data derived from the map; see [NOTICE.md](../NOTICE.md).
