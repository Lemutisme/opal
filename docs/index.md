# OAPL 开发者文档

OAPL（Optimal Advantage-based Policy Optimization with Lagged Inference Policy）是一种用于 LLM 后训练的 off-policy 强化学习算法。它利用 KL 正则化 RL 的闭式解，最小化训练策略与推理策略之间的散度，支持高度 off-policy 数据的有效训练。基于 [VeRL](https://github.com/verl-project/verl) 框架构建。

论文：https://arxiv.org/abs/2602.19362

---

## 文档目录

| 文档 | 内容简介 |
|------|----------|
| [algorithm.md](algorithm.md) | OAPL 算法理论：数学推导、公式、与 PPO/GRPO 的对比 |
| [paper_code_walkthrough.md](paper_code_walkthrough.md) | 论文与代码一一对照：公式、变量、训练步骤、online/offline/off-policy 语义与实现差异 |
| [core_loss.md](core_loss.md) | 核心损失函数实现：`compute_policy_loss()` 逐行解析、PPO baseline 算法 |
| [training_loop.md](training_loop.md) | 训练循环架构：入口、`RayOAPLTrainer.fit()` 步骤、在线/离线模式 |
| [workers.md](workers.md) | Worker 系统：`DataParallelOAPLActor`、FSDP workers、Ray 分布式模式 |
| [data_pipeline.md](data_pipeline.md) | 数据流水线：`DataProto` 协议、离线数据格式、奖励计算 |
| [configuration.md](configuration.md) | 配置参考：Hydra 配置系统、OAPL 专用参数、训练命令示例 |

## 推荐阅读顺序

1. **[algorithm.md](algorithm.md)** — 先理解算法理论和数学基础
2. **[paper_code_walkthrough.md](paper_code_walkthrough.md)** — 把论文公式、代码变量、训练步骤和实现差异一次串起来
3. **[core_loss.md](core_loss.md)** — 理解核心损失函数如何实现论文中的公式
4. **[training_loop.md](training_loop.md)** — 了解整体训练流程和数据流
5. **[workers.md](workers.md)** — 理解分布式训练中各 worker 的角色
6. **[data_pipeline.md](data_pipeline.md)** — 了解数据协议和预处理
7. **[configuration.md](configuration.md)** — 查阅配置参数参考

## 关键文件速查

| 文件 | 作用 |
|------|------|
| `verl/trainer/oapl/core_algos.py` | OAPL 损失函数 |
| `verl/trainer/oapl/ray_trainer.py` | 训练循环编排 |
| `verl/trainer/main_oapl.py` | 训练入口 |
| `verl/workers/actor/dp_actor_oapl.py` | OAPL Actor worker |
| `verl/workers/fsdp_workers_oapl.py` | FSDP worker 封装 |
| `verl/trainer/ppo/core_algos.py` | PPO/GRPO baseline 算法 |
| `verl/trainer/ppo/reward.py` | 奖励计算 |
| `verl/protocol.py` | `DataProto` 数据协议 |
| `verl/utils/torch_functional.py` | Tensor 工具函数 |
| `verl/trainer/config/oapl_trainer.yaml` | 默认配置 |
| `scripts/oapl_deepcoder_offline.sh` | 训练脚本 |
