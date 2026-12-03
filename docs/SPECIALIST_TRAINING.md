# 专项模型标准训练流程

单英雄专项训练以 `configs/training/ppo_specialist.json` 为模板，按需调整目标英雄及下表所示的两小时标准 PPO 超参。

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

1. 复制 `configs/training/ppo_specialist.json`，修改 `id`、说明、`config.hero` 和 `config.hero_pool`（以及上述两小时批次/学习率配置）。
2. 根据现用路由选择对应通用老师作为初始化权重并核对 SHA-256。
3. 提交配置后使用维护入口启动，并显式传入 `--hours 2`：

   ```bash
   python scripts/start.py train --name hero-<hero-slug>-specialist-<YYYYMMDD> --lane <P|Z|T|N> --profile configs/training/<target-profile>.json --initialization <general-teacher.pt> --hours 2 --gpus <idle-index> --max-restarts 0 --json
   ```

4. 核对实际 `gpu_config.json`：英雄、底座哈希、批次、学习率和熵终值、7200 秒目标及 `reference_kl_coef=0`。
5. 完成后记录耗时、更新数、综合得分 J 和终局战力，使用同种子 4,032 局独立评估对照 `best.pt` 与 `final.pt` 后再选模。

## 结果与保留

- 综合得分 J 使用 `net_objective_statistics.mean`，不是原始 `statistics.mean`；自动 `best.pt` 按原始 objective 选择，选模前应同时评估 `best.pt` 与 `final.pt`。
- 专项权重及本地私有实验数据存放在 `.sc2-local.json` 指向的本地目录中，不随公开仓库分发。关于专项训练与多教师蒸馏的研究分析见 [技术报告](TECHNICAL_REPORT.zh.md)。
