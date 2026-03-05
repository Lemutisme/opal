# Worker 系统

本文档详细介绍 OAPL 的分布式 worker 架构，包括 OAPL actor、FSDP worker 封装、以及 Ray 分布式模式。

---

## `DataParallelOAPLActor`

文件：`verl/workers/actor/dp_actor_oapl.py:36`

继承自 `DataParallelPPOActor`，覆写了 `update_policy()` 方法以使用 OAPL 损失函数。

### `update_policy(data: DataProto)` 完整流程

#### 1. 准备阶段

```python
self.actor_module.train()
temperature = data.meta_info["temperature"]

select_keys = ["responses", "input_ids", "attention_mask", "position_ids",
               "old_log_probs", "values", "token_level_rewards", "ref_log_prob"]
batch = data.select(batch_keys=select_keys).batch
```

从 `DataProto` 中提取训练所需的 tensor。

#### 2. Mini-batch 分割

```python
if has_multi_modal_inputs:
    dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
elif self.config.use_dynamic_bsz:
    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
else:
    dataloader = batch.split(self.config.ppo_mini_batch_size)
```

支持三种分批模式（均先分 mini-batch，再将每个 mini-batch 分 micro-batch 用于梯度累积）：
- **多模态输入** — 按 `ppo_mini_batch_size` 分 chunk，再按 `ppo_micro_batch_size_per_gpu` 分 micro-batch
- **动态 batch size** — 按 `ppo_max_token_len_per_gpu` 平衡 token 数量，自动分 micro-batch
- **固定 batch size** — 先按 `ppo_mini_batch_size` 分 mini-batch，再按 `ppo_micro_batch_size_per_gpu` 分 micro-batch

#### 3. 前向传播和损失计算（每个 micro-batch）

```python
# 提取数据
responses = data["responses"]
response_length = responses.size(1)
response_mask = attention_mask[:, -response_length:]
values = data["values"]                  # V̂*(x)
rewards = data["token_level_rewards"]    # token 级奖励
ref_log_prob = data["ref_log_prob"]      # π_vllm log-probs

# 前向传播，得到当前策略的 log-prob
entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature)

# === 核心：计算 OAPL 损失 ===
pg_loss, pos_loss, neg_loss, advantage, pos_advantage, neg_advantage, \
    residuals, pos_residuals, neg_residuals, high_residuals, low_residuals = \
    core_algos.compute_policy_loss(
        response_mask=response_mask,
        ref_log_prob=ref_log_prob,
        log_prob=log_prob,
        beta2=self.config.beta2,
        values=values,
        token_level_rewards=rewards,
    )
```

#### 4. 辅助损失

```python
# 熵正则化（可选）
if entropy_coeff != 0:
    entropy_loss = verl_F.masked_mean(entropy, response_mask)
    policy_loss = pg_loss - entropy_loss * entropy_coeff

# KL 损失（可选，可与 OAPL 损失叠加）
if self.config.use_kl_loss:
    kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
    kl_loss = verl_F.masked_mean(kld, response_mask)
    policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
```

#### 5. 反向传播和梯度更新

```python
# 梯度累积
if self.config.use_dynamic_bsz:
    loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
else:
    loss = policy_loss / self.gradient_accumulation

# 反向传播
loss.backward()

# 梯度裁剪 + 优化器步骤
grad_norm = self._optimizer_step()
```

#### 6. 指标收集

每个 micro-batch 收集以下指标：

| 指标 | 含义 |
|------|------|
| `actor/pg_loss` | OAPL 策略损失 |
| `actor/seq_forward_kl` | Sequence 级前向 KL |
| `actor/avg_advantage` | 平均优势 |
| `actor/iw_reward` | 重要性加权奖励（π/π_vllm 加权） |
| `actor/grad_norm` | 梯度范数 |
| `actor_aux/forward_kl` | Token 级前向 KL |
| `actor_aux/reverse_kl` | 反向 KL（IS 加权） |
| `actor_aux/pos_loss` | 正奖励样本的损失 |
| `actor_aux/neg_loss` | 负奖励样本的损失 |
| `actor_aux/pos_advantage` | 正奖励样本的平均优势 |
| `actor_aux/neg_advantage` | 负奖励样本的平均优势 |
| `actor_aux/is_token_ratio_*` | Token 级 IS ratio 统计 |
| `actor/is_seq_ratio_*` | Sequence 级 IS ratio 统计 |
| `residuals/avg_residuals` | 平均残差 |
| `residuals/max_residuals` | 最大残差 |
| `residuals/min_residuals` | 最小残差 |
| `residuals/avg_residuals_pos` | 正奖励样本的平均残差 |
| `residuals/max_residuals_pos` | 正奖励样本的最大残差 |
| `residuals/min_residuals_pos` | 正奖励样本的最小残差 |
| `residuals/avg_residuals_neg` | 负奖励样本的平均残差 |
| `residuals/max_residuals_neg` | 负奖励样本的最大残差 |
| `residuals/min_residuals_neg` | 负奖励样本的最小残差 |
| `residuals/avg_high_residuals` | 高残差（>0）的平均值 |
| `residuals/max_high_residuals` | 高残差（>0）的最大值 |
| `residuals/min_high_residuals` | 高残差（>0）的最小值 |
| `residuals/high_residuals_frac` | 高残差样本的比例 |
| `residuals/avg_low_residuals` | 低残差（<0）的平均值 |
| `residuals/max_low_residuals` | 低残差（<0）的最大值 |
| `residuals/min_low_residuals` | 低残差（<0）的最小值 |
| `residuals/low_residuals_frac` | 低残差样本的比例 |
| `actor/kl_loss` | KL 损失（当 `use_kl_loss=True` 时） |
| `actor/kl_coef` | KL 损失系数 |
| `actor/pos_loss_std` | 正奖励样本损失的标准差 |
| `actor/neg_loss_std` | 负奖励样本损失的标准差 |

---

## FSDP Worker 封装

文件：`verl/workers/fsdp_workers_oapl.py`

### `ActorRolloutRefWorker`

继承自 PPO 的 `ActorRolloutRefWorker`（`verl/workers/fsdp_workers.py`），覆写了 `init_model()` 方法。

关键区别：使用 `DataParallelOAPLActor` 替代 PPO actor。

```python
# fsdp_workers_oapl.py:121
self.actor = DataParallelOAPLActor(
    config=self.config.actor,
    actor_module=self.actor_module_fsdp,
    actor_optimizer=self.actor_optimizer,
)
```

`init_model()` 的流程：

1. **加载模型权重** — 从本地或 HDFS 路径
2. **构建 FSDP 包装的模型** — `_build_model_optimizer()` 返回 FSDP 模型、优化器、lr scheduler
3. **创建 Actor** — 实例化 `DataParallelOAPLActor`
4. **创建 Rollout** — 初始化 vLLM/SGLang 推理引擎
5. **创建 Ref Policy**（可选）— 也使用 `DataParallelOAPLActor` 但不带优化器
6. **创建 Checkpoint Manager** — 用于保存/加载 checkpoint

FSDP 配置选项：
- `param_offload` — 模型参数 offload 到 CPU
- `optimizer_offload` — 优化器状态 offload 到 CPU
- `reshard_after_forward` — FSDP2 专用，前向后重新分片
- `fsdp_size` — FSDP 分片组大小

### `AsyncActorRolloutRefWorker`

继承自 `ActorRolloutRefWorker`，用于异步 rollout 模式。额外提供：

- `execute_method()` — 供 vLLM 分布式执行器调用
- `chat_completion()` — 异步 chat 补全接口
- `wake_up()` / `sleep()` — 推理引擎的唤醒/休眠控制

---

## Worker 角色

OAPL 训练中涉及以下 worker 角色：

| 角色 | 类 | 功能 |
|------|-----|------|
| **ActorRollout** | `ActorRolloutRefWorker` | 策略训练 + rollout 生成（hybrid engine，同一 GPU） |
| **RefPolicy** | `ActorRolloutRefWorker` (ref mode) | 计算 π_vllm 的 log-probs |
| **Critic** | `CriticWorker` | 值函数估计（OAPL 中通常不使用，用 V* 替代） |
| **RewardModel** | `RewardModelWorker` | 模型打分（可选，通常用规则奖励替代） |

### Hybrid Engine

Actor 和 Rollout 共享同一组 GPU（`hybrid_engine=True`），交替进行训练和推理：

1. **训练阶段** — Actor 在 FSDP 模式下更新权重
2. **推理阶段** — 将权重同步到 vLLM/SGLang，生成 responses
3. **权重同步** — 通过 sharding manager 处理 FSDP ↔ vLLM 的权重转换

---

## Ray Single-Controller 模式

OAPL 使用 VeRL 的 single-controller 架构：

```
┌──────────────────────────────────────┐
│           Driver Process             │
│         (RayOAPLTrainer)             │
│                                      │
│    fit() 循环控制所有 worker          │
│    轻量级计算（优势、指标）            │
└──────────┬────────┬──────────────────┘
           │        │
    ┌──────┴──┐  ┌──┴──────┐
    │ Worker  │  │ Worker  │  ...
    │ Group 1 │  │ Group 2 │
    │ (GPU 0) │  │ (GPU 1) │
    │         │  │         │
    │ Actor   │  │ Actor   │
    │ Rollout │  │ Rollout │
    │ Ref     │  │ Ref     │
    └─────────┘  └─────────┘
```

- **Driver** — 单 CPU 节点上运行，通过 RPC 调用 worker 的计算函数
- **Worker Group** — 每个 GPU 上运行一个 worker 组，包含 colocated 的多个角色
- **Dispatch** 模式：
  - `ONE_TO_ALL` — 所有 worker 执行相同操作（如 `init_model`）
  - `DP_COMPUTE_PROTO` — 数据并行分发，每个 worker 处理子集

### 资源池管理

```python
resource_pool_spec = {
    "global_pool": [n_gpus_per_node] * nnodes,
}
mapping = {
    Role.ActorRollout: "global_pool",
    Role.Critic: "global_pool",
    Role.RefPolicy: "global_pool",
}
```

默认将所有角色放在同一个 global pool 中（共享 GPU 资源），通过 colocated worker 实现内存共享。
