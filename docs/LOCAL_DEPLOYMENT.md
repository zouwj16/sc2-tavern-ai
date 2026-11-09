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
Infestor and Kerrigan teachers (eight specialists). An
incomplete registry is an error, not a silent four-teacher run. `--base-only`
explicitly selects the four-teacher experiment. New supplied RL teachers trigger
the existing full-roster 3/3/3/1 calibration; neither specialist heroes nor their
evaluation cases are excluded.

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
