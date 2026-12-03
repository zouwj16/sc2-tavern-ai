# Changelog

## 1.1.0 – 2026-12-03

Open-source release cleanup, Wave-2 GPU acceleration, and technical report.

- **Wave-2 CUDA/JAX PPO acceleration**: recompute-P fused 32-token attention, BF16 fused LayerNorm and residual stream, chunked 2,048 rollout prediction, scatter-free embedding gather, and function-preserving zero-initialized residual deep critic (`-resvalue-`), reaching ~404k env steps/s end-to-end (~1.24M steps/s rollout) on a single RTX 5090.
- **16-round training and evaluation horizon** with map-side observation round capping at round 15 (`observation_round_cap: 15`) and independent `SC2NN` data Mod releases.
- **Unified production distillation recipe** (`configs/training/distill.json`, `value_weight=0.1`, 7.5% neutral router target confirmed inside 7%–8%) and strict reference-policy KL enforcement (`reference_kl_coef=0` except explicit distilled mixed-policy fine-tuning).
- **Bilingual technical report** ([EN](docs/TECHNICAL_REPORT.md) / [中文](docs/TECHNICAL_REPORT.zh.md)) and refreshed figures covering CUDA environment throughput, two-axis multi-teacher distillation, and 6,144-game GPU MCTS benchmarks.
- Cleaned temporary experiment configs, internal logs, and local-only references; fixed stale unit and GPU schedule tests.

## 1.0.0 – 2026-11-04

First public release.

- CUDA rule environment and Python reference rules for map version 1.3.5.16,
  64 hero IDs with 63 enabled (Zagara reserved).
- JAX PPO, online multi-teacher distillation with router calibration, evaluation,
  difficulty evaluation and batched CUDA MCTS.
- Galaxy export of the student into the map, with five difficulty levels.
- Released weights: student and T/P/Z/N race teachers (`models/`).
