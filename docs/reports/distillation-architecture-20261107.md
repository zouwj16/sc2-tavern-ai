# One-hour distillation architecture study (2026-11-07)

Status: experiments in progress. No architecture is approved from preliminary curves.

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
