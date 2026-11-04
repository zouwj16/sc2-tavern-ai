# Open pipeline / private deployment validation — 2026-11-04

The public code remains independent of a specific server, private checkpoints
and game artwork. Ignored local configuration restores the existing Windows SSH
entry, required five-specialist merge, GPU dependencies, checkpoint continuation
and dashboard. See [the maintained deployment contract](../../LOCAL_DEPLOYMENT.md).

## Changes

- One `.sc2-local.json` configuration boundary for launch, resume, evaluation and
  dashboard deployment. Source snapshots never include this file or local art.
- The private registry contains Swann, Evolution Chamber, Mengsk, Tychus and
  Archon; missing required specialists are errors. `--base-only` explicitly
  selects the four-teacher experiment. Supplied new RL teachers clear old fixed
  router identities and use the existing full-roster calibration.
- Existing specialists were converted once with the old audited migration code
  into 65 hero embedding rows and the 308-coordinate hero memory protocol.
  Original files and private provenance were retained. Historical conversion
  branches were not restored to production model import.
- Every maintained PPO profile now evaluates 64 games per hero in scope:
  4,032 for the current full roster, 64 for one specialist. Explicit current-code
  recovery applies this budget without rewriting historical evaluations.
- Chinese names/icons and hero portraits come from separately installed local
  assets. Shared browser rendering lives in `sc2shop/web/unit_assets.js`; the
  empty asset loader and unconditional art 404 were removed. Dashboard deployment
  warms real charts before handing over the port and supports rollback.
- Old worktree instructions and Windows menus point to this maintained checkout.

## Actual execution

`validation.json` contains compact, path-independent evidence. GPU startup used
commit `6808980`; continuation and nine-teacher distillation used `1ce8346`.
The final configuration-selection/Windows launcher adjustment is `dc8adf1`,
with three local configuration tests passed and the dashboard redeployed.
Commit `12e2294` additionally removed the stale mandatory `student_sha256`
assumption from the new-RL entry. Thirteen RL-import tests passed. A real
`start.py distill --rl-models T=... P=... Z=... N=... --prepare-only` then sealed
all nine teachers, pinned the default student's checksum, cleared the old fixed
router and requested 4,032 evaluation games. This preparation check did not run
a new calibration search; the existing calibration algorithm was unchanged.

- Server regression checks: **96 passed, 1 skipped, 12 subtests passed**. The
  skipped test requires the separately installed raw rule bundle. The server's
  existing test dependencies were used; no packages were installed.
- A bounded CUDA/JAX PPO run entered policy optimization with entropy 0.02,
  reference KL 0.3 and race-corrected card rewards. Actual initial, periodic and
  closing evaluations were 4,032 games.
- The run was saved at update 21 and resumed using the remaining **43.1157
  seconds** of its original 216-second budget. Model/Adam, unfinished worlds,
  Torch RNG and CUDA RNG all compared equal before continuation. Annealing hours
  remained 0.06; the deadline was rebased at activation. It advanced to update 22
  and completed. Short test budgets may overrun at a safe update/evaluation
  boundary; this is not a throughput benchmark.
- Online distillation actually loaded **four base plus five specialist teachers**,
  completed 132 updates / 135,168 environment steps, and saved
  `value_target_protocol=teacher-scaled-v1`. Both 4,032-game teacher/student
  baselines appeared on the real dashboard before the first student update.
- The actual chart API showed PPO **5 evaluations / 9 metric points**, and
  distillation **2 evaluations / 133 metric points**.
- Dashboard handover preserved all **47 / 48 / 48** development evaluation points
  from the three existing production student runs. A real unit ranking returned
  a Chinese name and a working icon HTTP response; portraits and shared script
  endpoints returned 200. The existing SSH dashboard URL stayed usable.

The temporary smoke runs, model copies and per-run compilation directories are
removed after their compact receipts are saved. The existing production models,
training histories, migrated private specialist bank, installed assets and
shared compilation caches are retained. No full four-hour production retraining
or map/gameplay test was performed for these deployment changes.
