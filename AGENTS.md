# Active training pipeline

- This checkout is the maintained open-source training, distillation, evaluation and dashboard code. Map editing remains in the sibling `sc2-dev` checkout. Do not restore retired launch/export implementations from the old worktrees.
- Keep machine configuration in untracked `.sc2-local.json` (or `SC2_LOCAL_CONFIG`). Use the same file in the GPU data root. Server addresses, private models and game art never belong in public defaults or commits. See `docs/LOCAL_DEPLOYMENT.md`.
- All launches use committed source snapshots. Use `scripts/start.py`, `scripts/continue.py`, `scripts/evaluate.py`, and `scripts/ops.py`; do not edit sealed runtimes or checkpoints to bypass validation.
- New and explicitly migrated evaluations use the full roster budget (currently 4,032 games), allocated across the selected heroes. Preserve historical results. Training and distillation evaluate about every 300 seconds on the learner GPU.
- A configured private six-specialist registry (Swann, Evolution Chamber, Mengsk, Tychus, Mothership Core, Reaper) is required unless `--base-only` is explicitly requested. New RL teacher batches recalibrate over all supported heroes, including specialist heroes; unchanged teacher identities may reuse their explicitly pinned router.
- Runtime model import accepts the current heroes63 observation protocol. Migrate old weights once outside the training hot path, keeping originals and provenance; do not reintroduce the removed historical migration branches into every launch.
- Resume preserves model, Adam, RNG, unfinished worlds and annealing progress; failure recovery recalculates the deadline from remaining training duration, with at most three automatic attempts.
- Never stop or change unrelated active training. Only stage this task's files. Do not publish a remote release or push to public/archived repositories without explicit authorization.
