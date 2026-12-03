# Repository engineering notes

- This repository is the maintained training, distillation, evaluation, MCTS search, dashboard, and Galaxy map-export pipeline for SC2 Tavern AI.
- Keep machine-local integration (remote GPU servers, private specialist models, game art) in untracked `.sc2-local.json` (or `SC2_LOCAL_CONFIG`). Never commit private addresses, private checkpoints, or third-party game assets. See `docs/LOCAL_DEPLOYMENT.md`.
- All launches use committed source snapshots via `scripts/start.py`, `scripts/continue.py`, `scripts/evaluate.py`, and `scripts/ops.py`; do not edit sealed runtimes or checkpoints to bypass validation.
- Reference-policy KL is enabled only for explicitly configured RL fine-tuning of a distilled mixed policy (`configs/training/student_finetune.json`, declaring `reference_kl_purpose=distilled-mixed-policy-finetune` and checking for four `router_scales` on the source checkpoint). All other training profiles use `reference_kl_coef=0`.
- Standard evaluations use the full roster budget (4,032 paired games across the 63 enabled heroes, or 4,032 games on the target hero for a single-hero specialist), with periodic evaluation every 300 seconds on the learner GPU.
- Resume preserves model, Adam, RNG, unfinished worlds, and annealing progress; failure recovery recalculates the deadline from remaining training duration (up to three automatic attempts).
- Run CPU unit tests with `python -m pytest` (`tests/unit`) and GPU parity tests on a CUDA/JAX host with `python -m pytest tests/test_*.py`.
