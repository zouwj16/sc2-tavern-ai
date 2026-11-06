# 专项模型标准训练流程

2026-11-06 用户确定：以「感染虫 · 强化学习 · 分层熵0.04 · 11-06」的两小时训练流程为后续专项模型标准。配置源为 [`configs/training/ppo_infestor.json`](../configs/training/ppo_infestor.json)，对应凯瑞甘实验 #33 的 PPO 参数。四小时感染虫对照是单独实验，不是默认流程。

## 固定配置

| 项目 | 标准值 |
| --- | --- |
| 训练时长 | 2 小时，单组、单 GPU |
| 采样环境数 `gpu.batch` | 4096 |
| 每次采样长度 `gpu.rollout` | 64，共 262144 条转移／更新 |
| `gpu.minibatch` / `gpu.microbatch` | 4096 / 2048 |
| PPO epochs | 1 |
| 学习率 | 3e-5 → 1.5e-5，按两小时训练进度线性衰减 |
| 分层熵 | 开启；系数 0.04 → 0.01，按两小时训练进度指数衰减 |
| PPO clip / target KL | 0.2 / 0.03 |
| GAE lambda | 0.95 |
| Value coefficient / gradient norm limit | 0.5 / 0.5，使用当前实现默认值 |
| 初始策略约束 `reference_kl_coef` | **0** |
| 训练随机种子 `gpu.seed` | 0 |
| 初评、周期评估、结束评估 | 各 4032 局；周期评估约每 300 秒 |
| 保存间隔 | 180 秒 |
| 对局长度 | 16 回合 |

实际 CUDA 批次以 `gpu` 字段为准，不能把 `config.envs`、`config.minibatch` 等旧后端字段当成实际 GPU 批次。两小时为训练阶段预算，包含编译、初评和周期服务；运行包准备、结束评估另计。训练在更新边界结束，可能比 7200 秒多一个更新周期。

## 启动与验收

1. 为目标英雄复制标准配置，只修改 `id`、说明、`config.hero` 和 `config.hero_pool`。保留其余 PPO、评估、回合及现行规则配置；不要把探索期的试验参数作为新默认值。`ppo_infestor.json` 的英雄是感染虫，其他英雄不能直接使用而不改目标。
2. 根据现用路由和用户指定选择对应通用老师，使用 `.sc2-local.json` 登记的模型并核对 SHA-256。感染虫使用 Z 通用老师，凯瑞甘本次使用 P 通用老师。不能仅凭英雄外观／种族猜底座，也不能把“沿用训练配置”理解为沿用已训练专项权重。
3. 提交本次配置后，使用维护入口启动；显式传 **`--hours 2`**。全局启动默认时长仍可能是四小时，不能只依赖 profile 中的 `config.hours`。普通新专项默认从老师权重创建新 Adam 和新对局；只有用户要求续训时才用 `--continuation` / `scripts/continue.py` 保留完整状态。

   ```powershell
   python scripts/start.py train --name hero-<hero-slug>-specialist-<YYYYMMDD> --lane <P|Z|T|N> --profile configs/training/<target-profile>.json --initialization <registered-general-teacher.pt> --hours 2 --gpus <idle-index> --max-restarts 0 --json
   ```

4. 核对实际 `gpu_config.json`：英雄、底座哈希、4096 批次、学习率和熵终值、7200 秒目标及 reference KL=0。确认训练进程存活、更新推进、初始评估和看板发布成功。不得改动或停止其他在跑任务。
5. 完成后记录耗时、更新数、综合得分 J 和终局战力，分开报告。训练曲线峰值、结束评估、独立新种子评估分别列示。接受或替换专项模型前，使用同种子 4032 局对照；160K 是本次凯瑞甘目标，不是所有英雄的共同合格线。

## 结果与保留

- 综合得分 J 使用 `net_objective_statistics.mean`，不是原始 `statistics.mean`。当前自动 `best.pt` 按原始 objective 选择，不能直接当成 J 最佳模型；对照评估 `best.pt` 与 `final.pt` 后再选模型。
- 先保存配置、初始化身份、曲线、逐局评估、汇总和清理清单，再处理无价值的检查点及运行副本。保留被采用的模型及所需完整续训状态，运行中的模型和检查点不清理。
- 实验数据、专项权重及游戏派生数据保存在私有目录，不推送公开仓库。展示沿用现有看板及终局 HTML 入口。
- 今天的参数探索和清理结果见 [凯瑞甘实验汇总](reports/kerrigan-ppo-speed-20261106.md)。本流程是用户选定的工程标准，并不意味着已证明两小时凯瑞甘超过四小时基线，也不意味着感染虫对照已结束。
