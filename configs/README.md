# 配置 / Configs

| 文件 | 用途 |
| --- | --- |
| `launch/defaults.json` | `scripts/start.py` 的默认数据根、时长、默认 profile 和资源下限 |
| `training/ppo.json` | 63 名英雄联合 PPO（从已有 GPU 权重继续训练） |
| `training/ppo_smoke.json` | 流水线冒烟测试：小批量、频繁存档与评测，不用于正式训练 |
| `training/ppo_specialist.json` | 单英雄专项 PPO 示例（斯旺）；`hero` 与 `hero_pool` 需一起修改 |
| `training/student_finetune.json` | 蒸馏后学生 PPO 微调（参考 KL、固定熵、critic 预热） |
| `training/distill.json` | 四族老师 → 学生的在线蒸馏 |
| `training/distill_environment.json` | 独立评测/蒸馏使用的正式环境协议 |
| `training/router_calibration.json` | 四族老师路由校准 |
| `training/live_rules_example.json` | 热规则覆盖示例 |
| `training/card_bans/` | 禁卡列表 |
| `deployment/difficulty_settings.json` | 发布地图中 1–4 级难度采样器参数（5 级为 argmax） |
| `rules/supported_maps.json` | 规则数据对应的地图版本 |

英雄表固定为 64 个 ID（`sc2shop/native/heroes.py` 的 `NAMES`），其中扎加拉保留 ID 但暂未启用，训练与评测使用其余 63 名英雄（`SUPPORTED_NAMES`）。

训练任务启动时会把已提交的代码和配置冻结到运行目录；之后修改这里不会影响正在运行的任务。用法见 [训练文档](../docs/TRAINING.md)。
