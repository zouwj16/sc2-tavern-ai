# One-hour distillation architecture study (2026-11-07)

Status: experiments in progress. No architecture is approved from preliminary curves.

## First-wave independent selection results

Same 4,032 cases, seed 2026110702; teacher objective 150,524.39. These rows use
the final checkpoint, not the best development point. All four completed their
one-hour stage (about 60.4 minutes including closing evaluation).

| Structure | Overall retention | Eight-specialist retention | Other 55 heroes | Objective gain over original | Paired 95% CI for gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 98.38% | 96.69% | 98.65% | — | — |
| FiLM | 99.17% | 98.70% | 99.25% | +1,191 | +465 to +1,921 |
| FFN 256 | 98.95% | 98.33% | 99.05% | +857 | +169 to +1,573 |
| Three layers | 99.26% | 97.79% | 99.49% | +1,317 | +575 to +2,115 |

Intervals use 2,000 paired bootstrap replicates stratified by hero. They measure
evaluation-case uncertainty for these fixed checkpoints, **not** variation
between independent training seeds, and are exploratory (multiple architectures
were screened). New training seeds and a reserved evaluation seed remain necessary.
FiLM's specialist gain is +3,233 (paired interval +807 to +5,609); the three-layer
specialist gain is +1,767, with an interval crossing zero. On these cases Kerrigan
remains weakest: 88.86% original, 91.74% FiLM, 92.80% wider FFN, 92.15% three layers.
Infestor improves from 94.86% to 97.26% with FiLM or three layers.

Warmed synchronized policy calls for a batch of 4,032 initial observations took
2.78 ms original, 2.78 ms FiLM, 2.92 ms wider FFN and 3.44 ms three layers (100
iterations each). These are one-GPU measurements on different physical 5090s,
including the call/synchronization overhead, not a production-game latency claim.

Independent evaluation of development-selected `best.pt` gives 98.61% original,
99.14% FiLM, 98.89% wider FFN, and 99.36% three layers. This is reported separately
from the final-checkpoint comparison to avoid selecting a different criterion
for each architecture.

Second wave: hero-specific output heads; FiLM plus three layers; FFN 256 plus
three layers; four layers. All remain one-hour runs from the original approved
student, not continuations of the first wave.

Additional prepared controls (not yet measured): independent per-hero FiLM tables,
and FFN widening with random new incoming features and zero outgoing weights.
The former removes sharing in the modulation generator while keeping the trunk
shared. The latter avoids duplicated hidden-feature symmetry and preserves old
weights verbatim; actual BF16 initialization equivalence still needs GPU checking.
These are separate configurations; running arms keep their original conversion.
The expanded local test selection passes 36 tests. Remote CPU Torch/JAX checks
for the independent modulation tables and hero residual heads also pass.

## Second-wave independent selection results

Same selection cases and teacher denominator; final checkpoints:

| Structure | Parameters | Overall retention | Eight-specialist retention | Other heroes | Warmed call, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hero output heads | 638,650 | 98.62% | 97.76% | 98.75% | 2.71 |
| FiLM + three layers | 663,212 | 98.66% | 97.19% | 98.89% | 3.42 |
| FFN 256 + three layers | 711,212 | 99.01% | 98.33% | 99.11% | 3.61 |
| Four layers | 712,108 | 98.96% | 97.97% | 99.12% | 4.00 |

None improves the first-wave tradeoff on this selection set. Hero heads and
FiLM + three layers have paired overall gain intervals crossing zero relative
to the original. The latter is a useful negative result: combining two helpful
changes did not automatically preserve their gains. Do not infer a universal
architecture ranking from one training seed.

Third and final exploration wave: independent hero modulation tables with two
or three layers; zero-output FFN widening; FiLM with zero-output FFN widening.
After this wave, freeze the candidate set and use the remaining budget for
training-seed replications and held-out confirmation. Additional specialist-only
diagnostic evaluations retain 4,032 total games, giving 504 per specialist; they
use a separate output location and do not replace the full-roster comparison.

## Question and controlled comparison

Can a student retain more of the eight-specialist / four-general-teacher mixture
within the existing one-hour distillation stage? The study has an eight-hour
research budget and uses four GPUs. Teacher identities, router scales, initial
student provenance, game rules, replay, sampling weights, losses, and learning-rate
schedule remain fixed across the first wave. Machine paths and hashes are in the
private experiment receipts, not this public report.

The primary metric is student **raw objective / teacher raw objective**, using
paired independent evaluation cases. Final-round power retention is secondary.
Neither is win rate, and raw objective is not the net composite J used in the
previous specialist PPO study. Report each specialist, all eight specialists
together, the remaining 55 heroes, and all 63 supported heroes. Each evaluation
uses 4,032 games (64 per hero), formal rules, and argmax policies.

The pipeline's one-hour budget starts after compilation and the initial teacher
and student evaluation. It includes replay warmup, learning and periodic
evaluation; closing evaluation may extend elapsed time slightly. Report this
training-stage time separately from total launch-to-completion time.

## First wave

| Run suffix | Structure | Parameters |
| --- | --- | ---: |
| 20261107 | Original, token width 128, 2 layers, FFN 128 | 512,940 |
| 20261107-2 | Hero-conditioned FiLM on both residual branches | 546,732 |
| 20261107-3 | FFN widened to 256 | 578,732 |
| 20261107-4 | Third residual relation layer | 612,524 |

All runs begin with the same approved student weights; new FiLM outputs and new
layer residual outputs are zero-initialized. FFN widening duplicates incoming
units and divides outgoing weights, with unequal divisions to permit symmetry
breaking during optimization. Unit tests check functional preservation in FP32.
BF16 execution is not bitwise invariant: the widened arm has a slightly different
initial policy in GPU evaluation. This is a measured limitation, not evidence of
learning before the first update. Equal configured seeds also do not guarantee
identical stochastic training trajectories across architectures.

These are hypotheses informed by [FiLM](https://arxiv.org/abs/1709.07871) and
[Net2Net](https://arxiv.org/abs/1511.05641); those papers do not establish gains in
this game. Existing Torch/JAX FiLM, layer and FFN support is reused. Conversion is
performed before sealing a launch, with source/target checksums and architecture
receipts. Existing runtimes and checkpoints are not modified.

## Validation plan

Use seed 2026110702 for independent selection, and reserve seed 2026110703 for
confirmation. The maintained checkpoint evaluator supports `--teacher-mixture`
to evaluate the run's frozen, checksum-verified teachers on the same cases as
students. Teacher identity comes from the run, never the current registry.
Compare final checkpoints first; development-selected best checkpoints are
reported separately. Promising structures need another training seed before a
recommendation. Throughput and inference time accompany quality, since a larger
network performs fewer updates in a fixed hour.

Implementation checks so far: 20 expansion/launch tests passed; 8 focused
expansion/teacher-evaluation tests passed after adding the paired teacher entry.
GPU teacher-mixture evaluation and final results remain pending.

## Additional candidate and checks

A hero-specific residual readout is prepared for a later wave: each hero has
separate zero-initialized kind-logit weights and local-candidate output weights,
while retaining the shared trunk and original heads. This tests whether output
parameter interference is a bottleneck without replicating the attention trunk.
Hero-vocabulary expansion also expands these residual tables. A test verifies
that changing one hero's residual tables does not change another hero's outputs.
The motivation is selective sharing rather than indiscriminate replication:
[context-based representations](https://arxiv.org/abs/2102.06177) and
[soft modularization](https://arxiv.org/abs/2003.13661) investigate this question
in multi-task reinforcement learning. The residual hero heads here are a simpler
project-specific experiment, not an implementation of either paper. The
[policy distillation paper](https://arxiv.org/abs/1511.06295) establishes the
multi-teacher consolidation setting; it does not predict this experiment's
retention under a fixed wall-clock budget.

29 focused local tests passed. Torch/JAX output and gradient comparisons for the
new heads and the existing entity variants passed on the remote CPU backend;
local Windows lacks JAX. The remote CPU run emitted a CUDA plugin warning because
GPUs were explicitly hidden; both assertions suites completed successfully.
A GPU execution check is still required before interpreting this candidate.

## Historical context (not a controlled architecture comparison)

| Historical run | Teacher count | Teacher objective | Student objective | Retention |
| --- | ---: | ---: | ---: | ---: |
| 20261103 | 4 general | 144,714 | 143,520 | 99.17% |
| 20261105 | 4 general + 6 specialist | 150,090 | 148,277 | 98.79% |

The stronger mixture raises the denominator; lower retention here coincides
with higher absolute student quality. These historical runs differ in mixture,
sampling and potentially other protocol details, so they do not isolate the
causal effect of specialist count. The new eight-specialist baseline has teacher
objective 150,754 on its initial 4,032 cases; all four first-wave arms reproduce
that same teacher result and pin identical teacher hashes.
