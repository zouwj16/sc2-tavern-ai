# 星际酒馆 AI

[English](README.en.md) · [中文技术报告](docs/TECHNICAL_REPORT.zh.md) · [Technical Report (EN)](docs/TECHNICAL_REPORT.md)

星际争霸 II 游戏大厅地图《星际酒馆时代服》（SC2 Tavern）商店阶段的强化学习 AI：
全显存 **CUDA 规则环境**、**JAX PPO**、双维度多教师在线蒸馏、GPU 批量随机 PUCT（MCTS），以及将训练好的网络量化并导出进地图的 **Galaxy 脚本工具**。地图内的电脑玩家完全离线本地运行，不需要联网、外部进程或 API 调用。

![训练与部署流水线](docs/assets/pipeline.png)

- **CUDA 规则环境**：31 个 CUDA C++ 文件（2,832 行代码）在 GPU 上实现全部商店、178 张卡牌、40 项升级、63 名启用英雄（64 ID）与动态菜单规则，单卡 32,768 局并行，观测/动作掩码/奖励不离开显存；单张 RTX 5090 端到端 PPO 吞吐达 **404k 环境步/秒**（含学习器）、纯采样达 **1.24M 步/秒**，相对旧 Python CPU 基线提速 **105×**。手写 Python 规则（`sc2shop/native`）作为参照引擎逐卡、逐英雄、逐局对拍。
- **训练与多教师蒸馏**：JAX PPO（Wave-2 BF16 残差流 + Recompute-P 融合注意力 + 零拷贝 DLPack）；支持 T/P/Z/N 四族教师与单英雄专项教师经价值校准路由器在显存内在线蒸馏为一个学生网络。
- **GPU 批量搜索**：全显存批量随机 PUCT（MCTS），在副本世界上展开，不修改真实对局；6,144 局配对实测相对纯前向稳定提升 +2.2%～+3.2% 净综合分。
- **地图内本地部署**：学生网络量化为 Q12 定点数，前向计算自动生成为星际 2 原生 Galaxy 脚本，权重写入独立数据 Mod；同一网络支持 1–5 级五档难度。
- **已发布模型**：学生模型（512,940 参数）与四个种族教师（各 711,180 参数），详见 [模型卡](docs/MODEL_CARD.md)。

![CUDA 规则环境吞吐跃迁](docs/assets/cuda_throughput.png)

## 实测结果

4,032 局配对评估（2026-11-04 v1.0.0 历史 15 回合基线，63 名英雄 × 64 局，正式卡池，永久评分，argmax；当前代码默认评估为 16 回合，详见 [docs/RESULTS.md](docs/RESULTS.md)）：

| 模型 | 参数量 | 综合目标 J | 第 15 回合战力 |
| --- | ---: | ---: | ---: |
| 学生（部署版，2 层） | 512,940 | 143,548 | 166,020 |
| 教师 T（人族，3 层） | 711,180 | 128,351 | 150,703 |
| 教师 P（星灵，3 层） | 711,180 | 138,054 | 157,558 |
| 教师 Z（异虫，3 层） | 711,180 | 150,255 | 180,507 |
| 教师 N（中立，3 层） | 711,180 | 125,808 | 136,108 |

战力是手写的单位价值代理估计；环境不模拟战斗，因此这些分数**不是实战胜率**。完整的吞吐优化、多教师蒸馏消融、6,144 局 MCTS 实测与五档难度曲线见 [技术报告](docs/TECHNICAL_REPORT.zh.md) 与 [docs/RESULTS.md](docs/RESULTS.md)。

![难度分级](docs/assets/difficulty.png)

## 快速开始

需要 Linux x86_64、NVIDIA GPU、CUDA 12.8（含 `nvcc`）和 Python 3.10。

```bash
python3.10 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --target envs/gpu-jax -r requirements-gpu-jax.txt
python -m pip install --no-deps -e .
python scripts/check_installation.py
(cd models && sha256sum -c SHA256SUMS)
```

运行一局 Python 参考规则（无需 GPU）：

```bash
python -m sc2shop.native --seed 17 --random-episode
```

评估学生模型、启动 PPO 冒烟测试、启动四教师在线蒸馏：

```bash
python scripts/evaluate.py checkpoint --root . --checkpoint models/student.pt --output runs/eval-student
python scripts/start.py train --local --initialization models/student.pt \
    --profile configs/training/ppo_smoke.json --hours 0.1
python scripts/start.py distill --local --hours 1
```

作业只运行**已提交**的代码：启动器会把当前 Git 提交复制到不可变运行目录后再执行。详见 [训练指南](docs/TRAINING.md)。

私有服务器、本地专项模型与显示素材可通过忽略入库的 `.sc2-local.json` 接入，详见 [本地部署](docs/LOCAL_DEPLOYMENT.md)。

## 英雄

英雄词表固定为 64 个 ID（`sc2shop.native.heroes.NAMES`），其中 63 名启用（`SUPPORTED_NAMES`）。扎加拉已预留 ID 与嵌入行，暂未启用。

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/TECHNICAL_REPORT.zh.md](docs/TECHNICAL_REPORT.zh.md) | 完整中文技术报告（训练框架、CUDA 环境、奖励、多教师与蒸馏、MCTS、部署） |
| [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) | Full English technical report |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 代码分层、规则环境、策略网络、PPO、蒸馏与搜索设计 |
| [docs/TRAINING.md](docs/TRAINING.md) | 安装、训练、蒸馏、评估、看板与测试命令 |
| [docs/RESULTS.md](docs/RESULTS.md) | 评估协议、公开模型成绩、吞吐与 MCTS 实测表 |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | 已发布权重规格、训练方式与局限 |
| [docs/MAP_DEPLOYMENT.md](docs/MAP_DEPLOYMENT.md) | 将模型量化并导出到星际 2 地图与数据 Mod |
| [docs/RULE_DATA.md](docs/RULE_DATA.md) | 静态规则表的来源与本地规则包重建 |

## 仓库包含与不包含的内容

- **包含**：全部训练、蒸馏、评估、GPU MCTS 与地图导出代码，从地图 1.3.5.16 导出的静态规则表（`sc2shop/native/data`），以及 `models/` 中的五个权重文件（1 学生 + 4 种族教师）。
- **不包含**：地图文件及解包脚本/XML、暴雪官方游戏文件与美术素材、离线数据集蒸馏、单英雄专项模型。需要原始规则包的工具（重建规则、集成测试、地图导出）需使用用户自己的地图与游戏副本本地生成，详见 [docs/RULE_DATA.md](docs/RULE_DATA.md)。

本项目与暴雪娱乐及《星际酒馆时代服》地图作者无关，详见 [NOTICE.md](NOTICE.md)。

## 许可证

代码与已发布模型权重采用 [MIT 许可证](LICENSE)。MIT 许可证不覆盖第三方游戏内容，详见 [NOTICE.md](NOTICE.md)。
