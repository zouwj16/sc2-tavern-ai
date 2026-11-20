# Private deployment without forking the public pipeline

The public code and default models remain usable on a standalone Linux CUDA host.
Machine-local integration belongs in `.sc2-local.json`, which Git ignores. Copy the
structure in `configs/launch/local.example.json` into the checkout and into the
GPU data root. `SC2_LOCAL_CONFIG` can select another local file. Public defaults
are merged with the checkout configuration, the explicit data-root configuration,
then the environment-selected configuration. Lists such as `teachers` are replaced.

The launch, resume, evaluation and dashboard entries all read this configuration.
Windows uploads committed public source; the remote entry receives the explicit
data root and reads the private configuration there. Runtime requests freeze the
selected teacher paths and JAX dependency directory. No private configuration or
game asset is included in the source archive.

## One-command workflows

For new hero specialists, use the [two-hour specialist standard](SPECIALIST_TRAINING.md),
whose configuration source is `configs/training/ppo_infestor.json`. Adapt the target
hero and registered teacher, and explicitly pass `--hours 2`; do not inherit the
global four-hour launch default or experimental Kerrigan profiles.

```bash
python scripts/start.py train --initialization /path/to/model.pt
python scripts/start.py distill --rl-models T=new-T P=new-P Z=new-Z N=new-N
python scripts/continue.py resume --run existing-run
python scripts/continue.py resume --run existing-run --current-code
python scripts/ops.py dashboard deploy --run existing-run
python scripts/ops.py dashboard tunnel
```

With `required_specialists: true`, distillation automatically merges the locally
registered Swann, Evolution Chamber, Mengsk, Tychus, Mothership Core, Reaper,
Infestor, Kerrigan, Archon, Medic, Overlord and Disruptor teachers (twelve specialists). An
incomplete registry is an error, not a silent four-teacher run. `--base-only`
explicitly selects the four-teacher experiment. New supplied RL teachers trigger
the full-roster calibration; neither specialist heroes nor their evaluation
cases are excluded. There is one production recipe, `configs/training/distill.json`,
used by `scripts/start.py distill` without a recipe selector. The neutral target
is 7.5%, with an independent confirmation required to fall inside 7%–8%; the
remaining target share is split equally among T/P/Z. The general race tolerance
cannot relax the neutral interval. Pinned routers must pass the same check;
unmeasured fixed scales cannot bypass it. Historical experimental JSON files
are retained as report evidence, not selectable production recipes.

The recipe uses a 4× specialist replay sampling weight
and a 0.75 hard-target weight for specialist rows. Other rows use 0.25 for hard
targets, and the value loss weight is 0.1. The launcher applies specialist
settings only when the resolved teacher roster includes specialists. These
settings affect training only. Keep the machine-local file focused on paths
and model identity unless the deployment needs to override the recipe.

Model checksums can be registered explicitly or pinned once while importing the
selected file. The public recipe does not require a pre-existing student hash.
Every frozen model record contains the resulting source and snapshot hashes.

Old specialist files must first be converted once into the current protocol;
production imports remain simple. Keep originals and a private migration receipt
with the source hash and architecture. The deployment registry points to the
converted files. Historical running packages and saved weights are never edited.

Optional PPO scene initialization uses the [scenario reset workflow](SCENARIO_RESETS.md):
private CPU memory-mapped banks, a bounded GPU cache, and at least 80% ordinary
round-one resets. Collection, conditional probes and reset benchmarks share the
maintained `scripts/scenario_curriculum.py` entry; scenario files are never public
launch defaults or deployment assets.

## Training action restrictions

Ground-discount scoring excludes all Liberator forms. Ordinary Battlecruiser
unit IDs `Battlecruiser` and `Battlecruiser2` remain included. Gravity support
eligibility still follows each unit's actual anti-air flag. CPU scoring and CUDA
score tables share the same classification; new run protocols record the list.

The current reward defaults value `DuskWing` at 500 and ordinary `Battlecruiser`
and `Battlecruiser2` at 600 each. Permanent evaluation scoring uses those same
values. These changes leave resource prices and observation economy values intact.

Map exports cap the policy's current-round observation at 15 in the shared entity
encoder, before token cache lookup. Game rounds, inference version checks and all
other observation fields retain their actual values. The deployment receipt
records `observation_round_cap: 15`. Training observations retain their normal
round encoding.

Oracle's two active skill pages require a choice in simulated policy rollouts
and evaluation. Both pages hide their cancel action to prevent reopening the
skill indefinitely. Ordinary upgrade menus retain their cancel and refund.

CUDA PPO and online distillation allow the Science Vessel hero's active skill
from round 9 onward. The first eight rounds still collect samples through the
hero's passive effect. The action restriction encodes the training prior that
the active skill is most useful late in the game. Standalone evaluation and
the map use normal skill timing.

### Hot training sale bans

CUDA PPO runs accept a permanent `banned_card_sales` list in `live_rules.json`.
Use the maintained publisher on the GPU host; it preserves all other live rules:

```bash
python scripts/training/live_rules.py --run /path/to/run --ban-sales 76
python scripts/training/live_rules.py --run /path/to/run --ban-sales 76,42 --validate-only
python scripts/training/live_rules.py --run /path/to/run --ban-sales none
python scripts/training/live_rules.py --run /path/to/run --status
```

IDs are existing integer card template IDs (76 is Kerrigan), not hero IDs.
Each publication replaces the whole list. The learner polls every five seconds
and applies it between PPO updates to **all training worlds**, including unfinished
games and both ordinary and scenario resets. It masks board and reserve sales;
deployment, sacrifice, fusion, mandatory choices and other actions retain their
normal semantics. A transformed card with the same template ID is also covered.
This is a training policy action restriction, not a change to the game engine or
formal evaluation. Evaluation devices do not install the list; evaluation-rule
publication rejects sale bans. The list is saved in full checkpoint live controls
and reapplied on resume. It has no per-reset file access or per-step host transfer.

Older immutable runtimes require one save/resume with `--current-code` before
the first publication; subsequent list updates require no restart. A maintained
stop records the pre-stop control plan so its shutdown deadline does not consume
the remaining training budget on resume. Check `live_rules_status.json` and
`live_rules_events.jsonl` for the applied list and exact update boundary.

Student fine tuning with race-corrected rewards uses a **full new distillation
checkpoint**, which carries `router_scales`:

```bash
python scripts/start.py train --profile configs/training/student_finetune.json \
  --initialization runs/new-distill/best.pt --balanced-reward
```

Reference-policy KL is disabled for all general/race teachers, specialists and
smoke tests, including their continuations. Only explicitly requested RL fine
tuning of a distilled mixed policy may use it. The dedicated
`student_finetune.json` profile declares
`reference_kl_purpose=distilled-mixed-policy-finetune` and retains coefficient 0.3;
launch also checks that the source contains four `router_scales`. Existing weights,
run names and `--balanced-reward` alone do not enable this constraint.
Launch, resume and hot-control publishers reject nonzero constraints without the
explicit mixed-policy purpose. An older teacher runtime can keep its immutable
baseline while a revisioned `reference_kl_coef=0` override disables it on resume.

Every maintained profile uses the full roster budget of 4,032 games. A full-roster run evaluates 64 games per hero. A single-hero run evaluates its one hero 4,032 times. Initial, periodic and closing evaluations share
the budget; the interval stays 300 seconds. `resume --current-code` applies this
budget to the new copied runtime without rewriting older evaluation points.
An explicit diagnostic `--episodes` is a separate, labelled experiment.

New training and evaluation episodes end after round 16. The standard PPO reward weights for rounds 14–16 are each 0.46/3; rounds 1–13 keep their previous weights. A legacy 15-entry rule schedule keeps its own last-two total when extended. This affects new source snapshots.

## Locally installed display assets

`asset_root` contains `unit_manifest.json` with a `units` mapping, its referenced
icon files, and optional `hero-portraits.json` / `hero-portraits.jpg`. The dashboard
loads Chinese unit labels and icons from this directory. Browser name cleanup
and icon rendering are shared in `sc2shop/web/unit_assets.js`. Without installed
game assets the public dashboard remains usable with unit IDs and placeholders.

Deploy warms a separate dashboard, reads the actual requested chart, then hands
over the port. A failed handover restores the previous service. Training is not
restarted. The SSH tunnel guardian reuses an already healthy forwarded dashboard.
