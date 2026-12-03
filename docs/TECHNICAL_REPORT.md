# SC2 Tavern AI: High-Throughput CUDA Rule Simulation, Multi-Teacher Distillation, and Batched MCTS for an Auto-Battler Shop Phase

[中文版](TECHNICAL_REPORT.zh.md)

## Abstract

Recent reinforcement learning systems for deck-building and auto-battler games (such as *Slay the Spire* and *Hearthstone Battlegrounds*) almost universally implement their game simulators on CPU clusters, operating under the assumption that branch-heavy card rules, nested triggers, and dynamic menus are poorly suited for GPUs. In this report, we present **SC2 Tavern AI**, an open-source training, distillation, search, and deployment stack for the shop phase of the *StarCraft II* arcade auto-battler *SC2 Tavern* (星际酒馆)—covering **178 card templates, 63 enabled heroes (64 IDs), 40 upgrades, 13 expansion packs, and 3,608 unit catalog entries**.

We demonstrate that complex card-game rules can be compiled directly into compact CUDA C++ kernels (**31 files, 2,832 lines of code**) running 32,768 worlds in parallel inside GPU memory. Paired with a zero-copy DLPack JAX PPO learner, a single RTX 5090 reaches **403,949 environment steps/s end-to-end** (learner included) and **1.24M steps/s** during rollout—over **100× faster** than our earlier Python CPU pipeline (3,848 steps/s), completing 2.7 billion environment steps in two hours. On top of this engine, we detail our proxy reward formulation (and why a learned combat outcome predictor is the more principled alternative), our **two-axis multi-teacher decomposition** (theoretically lossless hero specialists vs. pragmatic anti-collapse race teachers), **online sparse-routed GPU distillation** (including 24-run architecture and loss ablations), **GPU-resident batched stochastic PUCT (MCTS)** evaluated over 6,144 paired games, and **Q12 fixed-point Galaxy script deployment** that runs completely offline inside StarCraft II.

---

## 1. System Overview & Training Framework

![Training and deployment pipeline](assets/pipeline.en.png)

The repository is organized into three layers sharing a single static rule definition derived from map version 1.3.5.16 (`sc2shop/native/data/*.json`, each pinned by a `.sha256` digest):

| Layer | Location | Role |
| --- | --- | --- |
| Reference rule engine | `sc2shop/native/` | Readable Python implementation of all 178 cards, 63 heroes, 40 upgrades, menus, and scoring; serves as the parity oracle. |
| GPU rule environment | `sc2shop/gpu/*.cu, *.cuh` | World-parallel CUDA C++ implementation (31 files, 2,832 LOC); observations, legal masks, and rewards never leave VRAM. |
| Learning & search | `sc2shop/gpu/jax_training.py`, `merged_distillation.py`, `search.py` | Synchronous on-policy JAX PPO, online multi-teacher distillation with value routing, paired evaluation, and batched GPU MCTS. |

Around the core engine, `sc2shop/launching` seals committed Git snapshots into immutable run directories with explicit GPU/CPU leases and full-state checkpointing (model, Adam, RNG, unfinished worlds, live controls, and remaining wall-clock budget). `scripts/map_policy` compiles trained student networks into native StarCraft II Galaxy script.

### 1.1 Entity-Centric Policy Network

![Student network architecture](assets/architecture.en.png)

Earlier prototypes serialized card state into variable-length token sequences processed by `PackedSequence` GRUs, forcing a CPU synchronization on sequence lengths every step. We replaced that entire chain with a fixed-slot, **entity-centric Pre-LN Transformer** (`sc2shop/gpu/structured_policy.py`) where each logical slot is one token (**32 tokens × width 128**):

- **1 global token**: 409 scalar economy/phase features, hero ID (`65×32`) and menu-purpose (`27×32`) embeddings, 13 expansion-pack flags, plus typed hero-memory (`308→32→128`) and pending-reward encoders.
- **14 shop/hold tokens**: 8 shop slots + 6 reserve slots encoded via a shared card embedding (`301×32 → 128`).
- **7 board tokens**: main card embedding, 95 scalar card-state features, dense unit-composition features over 243 policy unit classes (weighted by share and $\log(1+n)$), unit descriptors, and up to 4 ordered merged-component role IDs.
- **10 menu-option tokens**: discover, upgrade, and target choices.

Empty slots are masked out of multi-head self-attention (4 heads × 32 dim). The policy head factorizes the 65 discrete actions across 14 action kinds:

$$\log \pi(a) = \log p(\text{kind}) + \log p(a \mid \text{kind})$$

where a shared local scorer evaluates each candidate action from `[readout, target_slot, global_token, kind_embedding]`, and the kind head combines `Linear(readout)` with within-kind evidence (`max` and `logsumexp`). Illegal actions are masked to $-\infty$. During PPO, we apply **hierarchical entropy regularization** with `stop_gradient` on $p(\text{kind})$ in the conditional term so that high-cardinality action kinds (e.g., 10 menu choices) do not spuriously bias action-kind probabilities.

The released **deployed student** uses 2 Transformer layers (`FFN=128`, **512,940 parameters**) to fit inside StarCraft II's per-frame script compute budget, while the four released **race teachers** use 3 layers (`FFN=256`, **711,180 parameters**). The codebase also supports function-preserving zero-initialized deeper layers, hero FiLM conditioning, and a residual deep critic (`-resvalue-`).

---

## 2. CUDA Rule Environment: Breaking the CPU Bottleneck

![CUDA rule environment throughput](assets/cuda_throughput.en.png)

Most card and auto-battler RL projects run environments on CPU worker pools and stream observations to GPU learners. In our historical Python CPU baseline (512 environments, PyTorch learner, 100 updates measured), environment stepping, Python object serialization, and batch packing consumed **60.21%** of total wall-clock time, capping end-to-end throughput at **3,848 environment steps/s**. Even an idealized zero-cost CPU environment would hit an Amdahl ceiling of 2.51× without also eliminating host-device transfers and sequence packing.

### 2.1 Why Complex Rules Fit CUDA

Card games look branchy on the surface, but auto-battler RL runs tens of thousands of independent episodes concurrently. We exploit this via four structural choices:

1. **World-level parallelism ("serial within a game, parallel across worlds")**: We never try to parallelize the 7 board slots inside a single trigger event—card triggers depend on ascending slot order and nested callbacks can mutate downstream slots. Instead, each world executes deterministically using an **explicit depth-first event stack** while **32,768 worlds execute in parallel** across GPU SMs.
2. **Compact device state & Philox RNG**: Every world lives in a flat device buffer (`~36 KB/world`) with compiled static rule tables (`tables.py`). We replaced 2,500-byte Mersenne Twister states with 64-byte counter-based **Philox RNG** streams (separate namespaces for gameplay, policy sampling, and MCTS). Card pools store per-template counts rather than shuffled card-instance arrays, drawing via warp prefix sums in ~11 µs across 4,096 worlds.
3. **Zero-copy DLPack & Wave-2 JAX optimizations**: CUDA kernels write observations, action masks, and rewards directly into device tensors consumed by JAX via **DLPack** without host round-trips. On the learner side, we eliminated padding-index atomic contention via out-of-range fill gathers, added a BF16 residual stream, custom Triton **recompute-P fused 32-token attention** (`fused_attention.py`), BF16 fused LayerNorm (`fused_norm.py`), chunked rollout prediction (2,048), streaming microbatch gradient accumulation, and XLA autotuning.
4. **Offline parity instead of hot-path checks**: No runtime assertions, shadow copies, or defensive validation run inside the hot kernels. Correctness is enforced offline by comparing CUDA transitions, menus, scoring, and full episodes against `sc2shop/native` (`tests/test_gpu_*.py`).

### 2.2 End-to-End Single-GPU Throughput

All numbers below are measured on a **single NVIDIA RTX 5090** and include full environment stepping, observation generation, policy inference, and PPO optimizer updates (not empty env stepping):

| Stage / Implementation | Envs | Model Params | End-to-End (steps/s) | Rollout-Only (steps/s) | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy Python CPU Env + PyTorch | 512 | 1.64M (GRU) | 3,848 | — | 1.0× |
| CUDA Env + JAX PPO (Initial baseline, 2h) | 32,768 | 711k (3L) | 200,780 | — | 52.2× |
| + Fused attention & streaming microbatch (2h) | 32,768 | 711k (3L) | 278,296 | — | 72.3× |
| **+ Wave-2 (BF16 stream, recompute-P, XLA autotune)** | **32,768** | **711k (3L)** | **403,949** | **1,237,609** | **105.0×** |
| Wave-2 with larger architecture (4L + FiLM + resvalue) | 32,768 | 1.52M (4L) | 342,745 | 1,254,542 | 89.1× |

In the 2-hour Wave-2 run (7,197 training seconds), a single RTX 5090 processed **2.70 billion environment steps** (375k steps/s wall-clock average including periodic 4,032-game evaluations and async checkpointing). Removing the CPU bottleneck fundamentally changed our research workflow: hypothesis tests, 24-run architecture ablations, and multi-billion-step RL runs became single-GPU, few-hour iterations.

Notably, the CUDA rule-engine kernels were written by **GPT-6.1-sol** and verified step-by-step against the Python reference implementation. Historically, even when GPU simulation was theoretically faster, the engineering cost of manually porting and debugging thousands of lines of branch-heavy game logic in CUDA kept most complex RL environments on CPU. With modern AI coding capabilities sharply lowering that barrier, refactoring diverse complex RL environments into CUDA becomes a practical lever for unlocking substantially higher RL training efficiency.

---

## 3. Reward Design: Analytical Proxy vs. Learned Combat Predictors

A fundamental distinction between *SC2 Tavern* and turn-based auto-battlers like *Hearthstone Battlegrounds* lies in combat resolution:

- In *Hearthstone Battlegrounds*, each player fields at most 7 minions whose attacks follow discrete turn-order rules; simulating combat directly in C++/Python is fast enough to generate true win/loss rewards during RL.
- In *SC2 Tavern*, a single board spawns dozens to hundreds of real-time *StarCraft II* units—each with 2D movement, collision, weapon range, attack speed, armor, splash damage, air/ground targeting, and active spells—fighting inside the SC2 engine. Re-implementing or running faithful RTS combat at millions of steps per second is impractical.

### 3.1 Board-Power Proxy & Survival Floors

We therefore model the RL task as a single-player shop-phase optimization problem (rounds 1–16; early released models were trained on rounds 1–15) without simulating combat or opponents. Rather than detailing every per-unit coefficient, the reward structure follows three high-level principles:

1. **Structured board power**: Each board card is scored from its unit base values, multiplicative upgrade/buff interactions, aura synergies, and crowd/diminishing-return terms. Step rewards are shaped by round-weighted increments across the episode, yielding the cumulative objective **J** and terminal power (**P15** / **P16**).
2. **Mid-game survival floors**: Pure late-game power maximization encourages greedy economy strategies that die in the mid-game. We apply steep penalties if board power falls below minimum thresholds at rounds 7, 8, and 9 (`5,000 / 15,000 / 25,000`).
3. **Strict separation of training and evaluation**: Training runs may use temporary shaping or card-race multipliers (`live_rules.json`), whereas all formal evaluations use a fixed permanent scoring protocol (`sc2shop/rl/evaluation_scoring.py`) and the map's formal card pool. We explicitly report board power as a **proxy metric, never as real in-game win rate**.

### 3.2 The Principled Alternative: Neural Combat Predictors

We view hand-engineered board power as a pragmatic engineering compromise rather than the theoretical ideal. The cleaner, more general solution is to train a **neural combat outcome predictor** (surrogate battle model) from real game replays or sampled SC2 engine fights—taking two opposing boards and predicting win probability and expected damage—similar to Riot Games' deep-learning surrogate approach for *Teamfight Tactics* ([Ran Cao, GDC 2023: *Simulating Teamfight Tactics Using Deep Learning for Fast Reinforcement Learning AI Training*](https://gdcvault.com/play/1029228/Machine-Learning-Summit-Simulating-Teamfight)). A learned combat predictor would automatically capture unit counters, air-vs-ground matchups, and positioning geometry without hand-tuning coefficients. Due to limited data-collection and engineering bandwidth, we did not build a combat predictor in this release and highlight it as the single highest-leverage future direction.

---

## 4. Two-Axis Multi-Teacher Training

![Multi-teacher training and distillation study](assets/multi_teacher_distill.en.png)

A natural question is why we do not simply train one large policy end-to-end across all 63 heroes and all card races. In practice, single-run joint PPO hits two distinct failure modes, motivating a **two-axis multi-teacher architecture** whose two axes have very different theoretical properties.

### 4.1 Axis A: Hero Specialist Teachers (Theoretically Lossless)

*SC2 Tavern* features 63 active heroes whose passive and active mechanics vary dramatically. When trained jointly in one PPO run, most conventional heroes learn well, but heroes with unusual economy loops, transformation mechanics, or unique resource curves (such as Kerrigan, Infestor, Swann, Evolution Chamber, Mengsk, Archon, Mothership Core, Reaper, Overlord, and Disruptor) **consistently stall at mediocre equilibria regardless of how long joint training runs**.

Training a dedicated single-hero specialist via PPO initialized from a strong base teacher (our standard 2-hour, 4,096-env recipe) breaks past these plateaus reliably. Crucially, because a player's hero is fixed before round 1, different heroes correspond to **disjoint, mutually exclusive sub-MDPs**. Optimizing per-hero policies separately and distilling them back into one hero-conditioned student is therefore **theoretically lossless with respect to optimality**.

Why joint PPO fails to discover these strategies—whether due to gradient interference across heterogeneous mechanics, insufficient exploration allocation to rare high-reward trajectories, or shared critic/representation distortion—remains an interesting open problem.

### 4.2 Axis B: Four Race Teachers T/P/Z/N (A Pragmatic, Suboptimal Compromise)

Our second axis trains four all-hero base teachers specialized in Terran (`T`), Protoss (`P`), Zerg (`Z`), and Neutral (`N`) compositions by applying training-only card-race reward multipliers.

Unlike per-hero splitting, **splitting teachers by race is theoretically suboptimal**: in a real match, the optimal policy can freely pivot between races or assemble cross-race hybrids depending on shop rolls, whereas a race-specialized teacher commits to one race archetype. We adopt it as a pragmatic workaround for a pervasive RL failure mode: **unconstrained joint RL rapidly mode-collapses onto whichever single race yields the highest proxy return** (typically Zerg), leaving Terran, Protoss, and Neutral builds under-explored unless strong regularization (such as KL constraints to a diverse prior) is enforced.

Solving strategy diversity inside a single unconstrained RL run—preserving competitive T/P/Z/N play without sacrificing cross-race optimality—remains an open research question.

> **Reference-policy KL discipline**: Across our pipeline, `reference_kl_coef` is strictly `0` for all base teachers, hero specialists, and scratch/continuation PPO runs. A nonzero reference KL (`0.3`, guarded by `reference_kl_purpose=distilled-mixed-policy-finetune` and a verified 4-scale router checkpoint) is permitted *only* when explicitly RL-fine-tuning an already distilled mixed student to prevent it from re-collapsing into a single race.

---

## 5. Online Multi-Teacher Distillation & Ablations

### 5.1 Calibrated Value Routing & GPU Online Distillation

To merge teachers into a single deployable student, we run **online distillation directly inside the CUDA environment** (`sc2shop/gpu/merged_distillation.py`):

1. **Value-scaled router**: Before round 8, every non-specialist decision evaluates eligible base teachers and selects $\arg\max_i (\alpha_i V_i(s))$; from round 8 onward, the selected teacher is locked for the remainder of the game so each episode executes a coherent race plan. Specialist heroes route directly to their dedicated specialist teacher.
2. **Router calibration** (`scripts/calibrate_router.py`): The scalar multipliers $\alpha = (\alpha_T, \alpha_P, \alpha_Z, \alpha_N)$ are calibrated across all 63 heroes to hit target game shares—currently **30.83% / 30.83% / 30.83% / 7.5%** for T/P/Z/N (with independent 64-games/hero confirmation requiring Neutral inside 7%–8%; earlier 10% neutral calibration used `[1.0, 0.9305, 0.8632, 0.9538]`).
3. **Mixed teacher/student replay**: Rollouts alternate between routed-teacher games (60%) and student-driven correction games (40%, DAgger-style state coverage) written into a fixed-capacity GPU ring FIFO buffer (524,288 decision-only rows). Sparse chunked routing executes only the active teacher per world after round 8. When specialists are present, specialist rows receive 4× replay sampling weight and 0.75 hard-target weight (vs. 0.25 for base rows); value regression weight is `0.1`.

### 5.2 Released Public Models (4,032 Paired Games, Historical v1.0.0 15-Round Baseline)

Evaluated on **2026-11-04** under the v1.0.0 15-round protocol across **4,032 paired games** (63 heroes × 64, identical seeds and expansion packs, formal card pool, permanent scoring, argmax; current code defaults to 16 rounds):

| Model | Role | Parameters | Objective **J** | Round-15 Power (**P15**) |
| --- | --- | ---: | ---: | ---: |
| `models/student.pt` | Deployed student (2L, FFN 128) | 512,940 | 143,548 | 166,020 |
| `models/teachers/T.pt` | Terran teacher (3L, FFN 256) | 711,180 | 128,351 | 150,703 |
| `models/teachers/P.pt` | Protoss teacher (3L, FFN 256) | 711,180 | 138,054 | 157,558 |
| `models/teachers/Z.pt` | Zerg teacher (3L, FFN 256) | 711,180 | 150,255 | 180,507 |
| `models/teachers/N.pt` | Neutral teacher (3L, FFN 256) | 711,180 | 125,808 | 136,108 |

*Note*: Specialist single-hero checkpoints trained during internal development are not distributed in this repository; `models/student.pt` and the four base race teachers are released under MIT.

### 5.3 Distillation Architecture & Loss Ablation Studies

When scaling the teacher roster to **4 base teachers + 8 hero specialists**, a key bottleneck appears: the compact 2-layer student retains ~98.6% of the teacher mixture across all 63 heroes, but drops to ~96.5% on the 8 specialists. We conducted a controlled **24-run architecture study** (12 exploratory structures + 4 finalists × 3 independent fresh training seeds, 1-hour wall-clock budget per run, evaluated on independent 4,032-game all-hero and 4,032-game 8-specialist suites):

| Student Architecture | Params | 1h Sample Rows/s | 4,032-Batch Median Latency | All-63 Retention | 8-Specialist Retention | 8-Spec Gain (95% Bootstrap CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2L Baseline (FFN 128) | 512,940 | 89,264 | 2.75 ms | 98.57% | 96.48% | — |
| 2L + Hero FiLM | 546,732 | 84,384 | 2.79 ms | 98.70% | 96.75% | +433 `[-228, +1,126]` |
| 3L Deeper (FFN 128) | 612,524 | 74,735 | 3.36 ms | 98.90% | 97.11% | +1,021 `[+299, +1,779]` |
| **4L Deeper (FFN 128)** | **712,108** | **64,855** | **3.97 ms** | **99.05%** | **97.45%** | **+1,562 `[+825, +2,298]`** |

**Key findings**:
- **Depth beats conditioning and width under a fixed wall-clock budget**: Despite 27% fewer training samples in 1 hour, 4 layers (zero-initialized residual expansion) improved 8-specialist retention by **+0.97 percentage points** with every seed positive and 95% CI strictly above zero, beating FiLM, independent per-hero FiLM tables, hero residual output heads, and wider FFN-256 layers.
- **Hard specialists still lag**: Even at 4 layers, Kerrigan (95.53%) and Infestor (96.04%) retain noticeably less than Swann (98.41%) or Tychus (99.26%), and 4L incurs +45% batch inference latency (affecting in-game Galaxy script budget).
- **Loss ablation (fixed 2L capacity)**: Lowering `value_weight` from `0.5` to `0.1` yielded the best mean retention (+76 all-hero, +513 on 8 specialists; CIs straddled zero) at zero inference cost and was adopted as the default in `configs/training/distill.json`. Upweighting teacher–student disagreement rows by 3× slightly helped specialists (+487) while slightly hurting all-hero mean (-249); combining both degraded all-hero retention (-642).

---

## 6. GPU-Resident Batched Stochastic PUCT (MCTS)

![GPU MCTS quality vs latency tradeoff](assets/mcts_tradeoff.en.png)

Because our entire rule environment lives in CUDA, we also built a **GPU-resident batched stochastic PUCT** engine (`sc2shop/gpu/search.py`, `search.cu`, `search_transition.cu`). Tree nodes, edge statistics, and copied hypothetical world states (~36,288 bytes/world) stay on GPU; real game states are never mutated, and chance nodes sample independent Philox streams (`--chance 2` per expansion, top-5 actions with prior floor 0.01, depth 4 environment actions, `ParallelSearch` aggregating root visits across 4 independent trees).

### 6.1 Main Benchmark (6,144 Paired Games)

Evaluated on a fixed Zerg policy (`672k` params, $\lambda=0.99$) across **6,144 paired games** (48 heroes × 128, permanent scoring, net objective **J** including mid-game floor penalties; single-decision latency measured on 48 complex round-14 states):

| Method | Net **J** | Gain vs Forward (95% CI) | Single-Decision Med / P95 | 6,144 Games (batch 384) |
| --- | ---: | ---: | ---: | ---: |
| Argmax Forward | 144,032 | +0.00% | 0.93 / 0.95 ms | 27.0 s |
| 1-Step Candidate Search | 144,840 | +0.56% `[+0.12, +1.00]` | 2.81 / 2.88 ms | 74.4 s |
| **8-Step Policy Rollout** *(non-MCTS)* | **146,843** | **+1.95% `[+1.43, +2.45]`** | **13.17 / 14.11 ms** | **401.0 s** |
| PUCT 4×16, $c=1.5$ | 145,692 | +1.15% `[+0.76, +1.55]` | 18.84 / 19.49 ms | 292.9 s |
| **PUCT 4×32, $c=0.5$ (Balanced)** | **147,393** | **+2.33% `[+1.84, +2.84]`** | **36.72 / 38.20 ms** | **576.1 s** |
| PUCT 4×64, $c=1.5$ | 147,683 | +2.53% `[+2.08, +3.00]` | 72.18 / 75.71 ms | 1,114.5 s |
| **PUCT 4×64, $c=0.5$ (High-Quality)** | **148,406** | **+3.04% `[+2.54, +3.55]`** | **72.69 / 75.90 ms** | **1,100.0 s** |
| PUCT 4×128, $c=1.5$ | 148,058 | +2.80% `[+2.32, +3.28]` | 142.73 / 148.67 ms | 2,148.7 s |
| PUCT 4×256, $c=1.5$ | 148,685 | +3.23% `[+2.74, +3.73]` | 283.09 / 293.21 ms | 4,302.2 s |

An **independent new-seed confirmation** (6,144 fresh games) verified the gains: 8-step rollout **+1.74%** `[+1.22, +2.24]`, PUCT 4×32 $c=1.5$ **+1.73%** `[+1.30, +2.16]`, and PUCT 4×32 $c=0.5$ **+2.23%** `[+1.74, +2.73]`.

### 6.2 Practical & Negative Findings

- **Modest, real gains**: Search adds a clean, reproducible **+2.2% to +3.2%** net J improvement—useful for offline analysis or high-compute play, but not an order-of-magnitude leap over a well-trained RL policy.
- **Exploration & batching**: Lower exploration ($c=0.5$) consistently outperformed $c=1.5$ given strong policy priors. Tuning CUDA transition block size (`transition_block=1`) gave a bit-identical **+20.4%** speedup on 4×16; scaling batch size to 1,536 parallel games completed 6,144 games of `4×32, c=0.5` in **349.6 s** using 6.85 GiB of tree VRAM. Under synchronous profiling (4×64), compute splits into **57.2% network eval, 27.3% CUDA env transition, 6.7% observation, 5.4% select/copy, and 3.1% backprop**.
- **Simple rollout is a strong baseline**: 8-step policy rollout (top-5 actions × 4 chance branches, `prior_weight=0.25`) delivers ~80% of balanced MCTS's gain at nearly one-third the single-decision latency (13.2 ms vs. 36.7 ms).
- **What did *not* help**: Increasing chance samples from 2 to 8 (4×128, no significant gain), restricting search to round ≥ 7/10, active-root batch compaction (-494 J and extra JIT overhead), and skipping cached-leaf network calls all underperformed simpler budget/exploration tuning.

---

## 7. In-Game Galaxy Deployment & Five-Level Difficulty

![Five difficulty levels from one model](assets/difficulty.en.png)

To make the AI playable directly by *StarCraft II* players without external processes, network connections, or API fees, `scripts/map_policy/entity/export.py` folds static projections, drops the value head, quantizes weights to **Q12 fixed-point** (`value × 4096`, 16-bit integers) stored in an independent data Mod (`SC2NNWeights.xml`), and generates native **Galaxy script** for the full Transformer forward pass. Execution is sliced against a per-frame compute budget (`400,000` ops) so multiplayer matches do not stutter.

A single deployed student powers all **five difficulty levels** (`configs/deployment/difficulty_settings.json`): Level 5 plays pure argmax, while Levels 1–4 stochastically replace development moves (buy, hold, reroll, tier-up) from round 3 onward with temperature-80 samples from the top-12 candidates (never degrading selling, positioning, menus, or hero skills). Measured across 4,032 paired games, round-15 power scales smoothly from **50.9%** (Level 1: 84,526) → **63.9%** (106,135) → **76.8%** (127,583) → **87.4%** (145,251) → **100%** (Level 5: 166,173).

---

## 8. Limitations & Open Problems

1. **No combat simulation or combat predictor**: All training rewards and evaluation scores (`J`, `P15`) are analytical board-power proxies, not actual win rates. Replacing the hand-tuned proxy with a neural combat outcome predictor trained on real SC2 fights is the clearest path toward stronger real-game play.
2. **Why joint RL stalls on atypical heroes**: Understanding the exact optimization/representation barrier that prevents single-run PPO from mastering atypical hero mechanics—while 2-hour per-hero specialist PPO succeeds—merits systematic study.
3. **Eliminating suboptimal race decomposition**: Achieving balanced T/P/Z/N diversity within a single RL run without collapsing to one race or paying the cross-race optimality cost of separate race teachers remains open.
4. **Distillation retention under strict deployment budgets**: Closing the remaining 3–5% specialist retention gap on hard heroes (Kerrigan, Infestor) without exceeding StarCraft II's in-game Galaxy script compute budget.
5. **Version coupling**: Static rule tables reflect *SC2 Tavern* v1.3.5.16; downstream map balance patches require re-exporting rules and retraining.
