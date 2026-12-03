# Training, distillation and evaluation

All GPU jobs run on a Linux machine with an NVIDIA GPU. Everything in this guide
was run on RTX 5090 GPUs (sm_120); other recent GPUs should work because kernels
are compiled for the detected architecture.

## Requirements

| | |
| --- | --- |
| OS | Linux x86_64 |
| GPU | NVIDIA; the launcher requires ≥ 8 GB free GPU memory per job |
| CUDA | driver and toolkit 12.8 with `nvcc` |
| Python | 3.10 |
| RAM | ≥ 16 GB free for PPO, ≥ 64 GB for distillation |
| Disk | ≥ 16 GB free under the data root |

## Install

```bash
python3.10 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt           # torch 2.7.1+cu128, numpy, psutil, tensorboard
python -m pip install --target envs/gpu-jax -r requirements-gpu-jax.txt   # JAX 0.6.2 + CUDA 12 wheels
python -m pip install --no-deps -e .
python scripts/check_installation.py
(cd models && sha256sum -c SHA256SUMS)
```

JAX is installed into its own directory so that its CUDA wheels do not replace
the ones PyTorch uses. Jobs put that directory on `PYTHONPATH` and preload its
cuDNN automatically.

### Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `SC2_JAX_DEPS` | `<root>/envs/gpu-jax` | directory with the JAX installation |
| `SC2_NVCC` | `/usr/local/cuda/bin/nvcc` | CUDA compiler used for the environment kernels |
| `SC2_CUDA_ARCH` | detected, e.g. `sm_120` | target architecture for `nvcc` |
| `SC2_GPU_KERNEL_CACHE` | inside the run | directory for compiled kernels |

The first job compiles the CUDA kernels (a few minutes) and caches them by source
hash and architecture; JAX compilations are cached under `<root>/cache`.

## Data root and run names

For a private training server, put connection details, the JAX directory, model
registry and installed game art in the ignored `.sc2-local.json` in both the
checkout and the data root. See [local deployment](LOCAL_DEPLOYMENT.md). All
entry points share this configuration; keep public defaults machine independent.

`--root` (default `.` from `configs/launch/defaults.json`) is where jobs write:

```text
runs/<run name>/     checkpoints (best.pt, latest.pt, final.pt), metrics, evaluations, logs
launches/<id>/       launch requests and status
cache/               JAX compilation cache
releases/<run>/      sealed copy of the code each run executes
```

Relative paths in configs and on the command line (for example
`models/student.pt`) are resolved against the data root.

Run names follow `<target>-<purpose>-<YYYYMMDD>[-<n>]` with target
`race-p|race-z|race-t|race-n|hero-<name>|student|mixed` and purpose
`rl|finetune|specialist|distill|eval`, for example `student-finetune-20261104`.
A name cannot be reused; omit `--name` to get a generated one.

### Jobs run committed code

`scripts/start.py` copies the **committed** state of the checkout into the run
directory and executes that copy, so a running job is never affected by later
edits. Commit (or stash) your changes before launching; uncommitted edits are not
part of the job. This is why the launcher needs a Git checkout.

## PPO

```bash
# Smoke test: about 6 minutes, small batch, frequent evaluations
python scripts/start.py train --local --initialization models/student.pt \
    --profile configs/training/ppo_smoke.json --hours 0.1

# Fine-tune a newly distilled student with its saved race correction coefficients
python scripts/start.py train --local --initialization runs/new-distill/best.pt \
    --profile configs/training/student_finetune.json --balanced-reward --hours 4

# Continue training a teacher
python scripts/start.py train --local --initialization models/teachers/Z.pt --lane Z --hours 4
```

`--dry-run` checks GPUs, CPU cores, memory and disk and prints the request
without starting anything. `--gpus 0,1` and `--cpus` pin resources; by default the
launcher picks idle ones and holds a lease on them until the job exits.

On one RTX 5090, `ppo.json` (711k 3-layer teacher, 32,768 envs) runs at about
404k environment steps/s end-to-end including the Wave-2 JAX learner (~1.24M steps/s
during rollout).

### Training from scratch

PPO jobs always start from a weights file. To start from random weights with the
architecture of a released model:

```bash
python scripts/init_policy.py --template models/teachers/T.pt --output models/random-teacher.pt --seed 0
python scripts/start.py train --local --initialization models/random-teacher.pt --lane T --hours 4
```

A random policy scores far lower (J ≈ 53k after a 6-minute smoke run, against
≈ 147k when starting from the student); expect long runs.

### Teacher checkpoints and Zagara

The teachers have hero embeddings for 63 heroes. When a teacher initializes a new
job, a zero row for Zagara's reserved ID is appended (`prepare_hero_slots`) and
recorded in the run; all other weights are copied exactly.

### Stop, resume, extend

```bash
python scripts/continue.py status --run student-finetune-20261104
python scripts/continue.py stop   --run student-finetune-20261104
python scripts/continue.py resume --run student-finetune-20261104 --hours 2
python scripts/continue.py extend --run student-finetune-20261104 --hours 2
```

`resume` restores model, optimizer, RNG and game worlds from `latest.pt`.
Fault recovery uses the saved remaining training duration to recalculate the
deadline, preserves annealing progress, and permits at most three attempts.
Use `--current-code` to create a new frozen runtime for a protocol-compatible
fix; this also applies the current 64-games-per-hero evaluation budget.

### Live controls

Learning rate, entropy and reward rules can be changed while a run is training;
they take effect at the next update boundary and are logged in the run:

```bash
python scripts/ops.py control parameter --run runs/<name> --lr 1e-4
python scripts/ops.py control rules --help
python scripts/ops.py control schedule --help
```

See `configs/training/live_rules_example.json` for the reward-rule format.

## Online distillation

New distillation uses `value_weight=0.1` in `configs/training/distill.json`
with the existing student architecture; see the [technical report](TECHNICAL_REPORT.md)
for the distillation architecture and loss studies.

```bash
python scripts/start.py distill --local --hours 1
```

`distill.json` names the four teachers, the initial student
(`models/student.pt`; use `scripts/init_policy.py --template models/student.pt`
for a random one) and the router scales. Teachers and student can also be given
on the command line:

```bash
python scripts/start.py distill --local --rl-models T=models/teachers/T.pt P=models/teachers/P.pt \
    Z=models/teachers/Z.pt N=models/teachers/N.pt --student models/student.pt
```

Distillation needs about 64 GB of free RAM for its decision history. Set
`"wait_for_dashboard": true` in the config if you want the job to wait until the
dashboard shows its baseline before training.

Private deployments can register the twelve specialist teachers in the local
configuration with `required_specialists: true`; they are then automatically
included even when only the four new RL teachers are supplied. `--base-only`
explicitly omits them. An incomplete required registry refuses the launch.

### Router calibration

The router scales each teacher's value estimate so that, over all supported
heroes, the teachers receive the target shares of games in
the single `distill.json` recipe (`router_target`, approximately
30.83/30.83/30.83/7.5% for T/P/Z/N). Both search and independent confirmation
must keep neutral inside 7%–8%, regardless of the general race tolerance:

```bash
python scripts/evaluate.py calibrate-router --root . \
    --output runs/router-calibration
```

The scales are written to `router.json` in the output directory; copy them into
`router_scales` of the distillation config.

## Evaluation

Initial, periodic and closing evaluations use the full roster budget of 4,032
games. All-hero runs allocate 64 games to each hero. A specialist uses all
4,032 games for its selected hero. The periodic interval is 300 seconds.
Explicit smaller diagnostic budgets are not full production evaluations.

```bash
# Full paired evaluation (4,032 games: 63 heroes × 64), any number of checkpoints
python scripts/evaluate.py checkpoint --root . --checkpoint models/student.pt \
    --checkpoint models/teachers/Z.pt --output runs/eval-models

# Difficulty levels 1–5 with the sampler settings used in the released map
python scripts/evaluate.py difficulty --root . --checkpoint models/student.pt --output runs/difficulty

# Search: argmax against CUDA MCTS at several simulation budgets
python scripts/evaluate.py search --root . --checkpoint models/student.pt \
    --budgets 0,32 --batch 48 --output runs/search
```

`scripts/evaluate.py` re-executes itself with the JAX environment; call it
rather than the underlying scripts. Evaluations of a run directory use the rules
that run was trained under (`--run runs/<name>`). See [RESULTS.md](RESULTS.md).

## Dashboard

```bash
python scripts/ops.py dashboard serve --scan . --port 8765
```

opens a read-only web dashboard on `localhost:8765` with training curves,
evaluations and per-hero rankings for every run under the data root. It reads
files only and can be started or stopped at any time.

## Remote launches from Windows

On Windows the entries can upload the committed checkout to a Linux host over SSH
and run there. Add a `remote` section to the Git-ignored `.sc2-local.json` (or a
file selected via `SC2_LOCAL_CONFIG`; see `configs/launch/local.example.json` and
[local deployment](LOCAL_DEPLOYMENT.md)) rather than editing tracked
`configs/launch/defaults.json`:

```json
"remote": {"host": "user@gpu-host", "port": 22, "python": "/path/to/venv/bin/python", "root": "/data/sc2-tavern"}
```

Then omit `--local`: `python scripts/start.py train --initialization models/student.pt`.
`--local` always runs on the current machine.

## Tests

```bash
python -m pip install -r requirements/test-cpu.txt   # CPU-only, no GPU needed
python -m pytest                                     # tests/unit
python -m pytest tests/test_*.py                     # GPU parity tests (CUDA host, JAX environment)
```

Unit tests that need the map-derived rule bundle are skipped without it; see
[RULE_DATA.md](RULE_DATA.md). For the GPU tests, run them with the JAX
environment on `PYTHONPATH` and its cuDNN preloaded, as the job launcher does:

```bash
J=envs/gpu-jax
export PYTHONPATH=$J LD_PRELOAD=$J/nvidia/cudnn/lib/libcudnn.so.9 LD_LIBRARY_PATH=$J/nvidia/cudnn/lib
```
