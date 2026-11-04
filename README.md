# 星际酒馆 AI

[English](README.en.md)

星际争霸 II 街机地图《星际酒馆》（SC2 Tavern）商店阶段的强化学习 AI：
GPU 上的 CUDA 规则环境、JAX PPO、在线多教师蒸馏、批量 MCTS，以及把训练好的
网络部署进地图的 Galaxy 导出工具。地图里的电脑玩家直接运行这个网络，不需要联网
或外部进程。

![训练流程](docs/assets/pipeline.png)

- **CUDA 规则环境**：商店、卡牌、升级、英雄技能和发现菜单都在 GPU 上实现，数千局
  并行；观测、动作掩码和奖励不离开显存。手写的 Python 规则（`sc2shop/native`）作为
  参照，逐卡、逐英雄、逐局对拍。
- **训练**：JAX PPO；T/P/Z/N 四个种族教师通过路由器在线蒸馏为一个学生网络。
- **搜索**：GPU 批量随机 PUCT，在副本世界上展开，不修改真实对局。
- **地图部署**：学生网络量化为 Q12 定点数，前向计算生成为 Galaxy 脚本，权重放在
  独立数据 Mod 中；同一网络提供 1–5 级难度。
- **已发布模型**：学生（512,940 参数）和四个种族教师（各 711,180 参数），
  见[模型卡](docs/MODEL_CARD.md)。

## 结果

4,032 局配对评估（63 名英雄 × 64 局，正式卡池，argmax）：

| 模型 | J | 第 15 回合战力 |
| --- | --- | --- |
| 学生 | 143,548 | 166,020 |
| 教师 T | 128,351 | 150,703 |
| 教师 P | 138,054 | 157,558 |
| 教师 Z | 150,255 | 180,507 |
| 教师 N | 125,808 | 136,108 |

战力是手写的单位价值估计；环境不模拟战斗，所以这不是胜率。地图难度、路由器校准、
搜索和吞吐量见 [docs/RESULTS.md](docs/RESULTS.md)。

![难度分级](docs/assets/difficulty.png)

## 快速开始

需要 Linux、NVIDIA GPU、CUDA 12.8（含 `nvcc`）和 Python 3.10。

```bash
python3.10 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --target envs/gpu-jax -r requirements-gpu-jax.txt
python -m pip install --no-deps -e .
python scripts/check_installation.py
sha256sum -c models/SHA256SUMS
```

运行一局 Python 参照规则（无需 GPU）：

```bash
python -m sc2shop.native --seed 17 --random-episode
```

评估学生模型、启动 PPO 微调、在线蒸馏：

```bash
python scripts/evaluate.py checkpoint --root . --checkpoint models/student.pt --output runs/eval-student
python scripts/start.py train --local --initialization models/student.pt \
    --profile configs/training/ppo_smoke.json --hours 0.1
python scripts/start.py distill --local --distill-config configs/training/distill.json --hours 1
```

作业只运行**已提交**的代码：启动器把提交状态复制到运行目录后再执行。详见
[训练指南](docs/TRAINING.md)。

私有服务器的一键启动、自动五专项合版、续训和带本地素材的看板使用同一份
忽略入库的 `.sc2-local.json`，见[本地部署](docs/LOCAL_DEPLOYMENT.md)。评估统一
每位英雄64局；服务器地址、专项权重和游戏贴图不需要进入开源仓库。

## 英雄

英雄词表固定为 64 个 ID（`sc2shop.native.heroes.NAMES`），其中 63 名启用
（`SUPPORTED_NAMES`）。扎加拉已预留 ID 和嵌入行，暂未启用。

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 代码结构、规则环境、网络、PPO、蒸馏、搜索 |
| [docs/TRAINING.md](docs/TRAINING.md) | 安装、训练、蒸馏、评估、看板、测试 |
| [docs/RESULTS.md](docs/RESULTS.md) | 评估协议和全部实测数字 |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | 已发布权重、训练方式和局限 |
| [docs/MAP_DEPLOYMENT.md](docs/MAP_DEPLOYMENT.md) | 把模型导出到地图 |
| [docs/RULE_DATA.md](docs/RULE_DATA.md) | 规则数据的来源和重建 |

以上文档为英文。

## 仓库包含与不包含的内容

包含：全部训练、评估、搜索和地图导出代码，从地图 1.3.5.16 导出的静态规则表
（`sc2shop/native/data`），以及 `models/` 中的五个权重文件。

不包含：地图文件和从中解包的脚本或数据、暴雪的游戏文件、离线数据集蒸馏、单英雄
专项模型。需要原始规则数据的工具（规则重建、集成测试、地图导出）要求你用自己的
地图和游戏副本生成，见 [docs/RULE_DATA.md](docs/RULE_DATA.md)。

本项目与暴雪娱乐及《星际酒馆》作者无关。详见 [NOTICE.md](NOTICE.md)。

## 许可证

代码和权重采用 [MIT 许可证](LICENSE)。MIT 许可证不覆盖第三方的游戏内容，
见 [NOTICE.md](NOTICE.md)。
