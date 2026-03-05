# 训练循环架构

本文档详细介绍 OAPL 训练循环的完整流程，从入口到每个训练步骤的内部逻辑。

---

## 入口

### `verl/trainer/main_oapl.py::run_oapl()`

训练通过 Hydra 配置启动：

```bash
python -m verl.trainer.main_oapl [hydra overrides...]
```

`run_oapl()` 的执行流程：

1. **初始化 Ray** — 设置分布式运行环境（`ray.init()`）
2. **启动 TaskRunner** — 在 Ray remote actor 中执行主训练逻辑
3. **TaskRunner.run()** 内部：
   - 加载模型和 tokenizer
   - 根据 `actor.strategy`（fsdp/megatron）选择 worker 类
   - 从 `verl/workers/fsdp_workers_oapl.py` 导入 OAPL 专用的 `ActorRolloutRefWorker`
   - 配置 resource pool 和 role-worker 映射
   - 加载 reward manager
   - 创建训练/验证 dataset
   - 实例化 `RayOAPLTrainer`
   - 调用 `trainer.init_workers()` + `trainer.fit()`

### Worker 类选择逻辑

```python
# main_oapl.py:136-161
if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
    from verl.workers.fsdp_workers_oapl import ActorRolloutRefWorker  # OAPL 专用
    actor_rollout_cls = ActorRolloutRefWorker
elif config.actor_rollout_ref.actor.strategy == "megatron":
    from verl.workers.megatron_workers import ActorRolloutRefWorker   # 通用 Megatron
```

OAPL 使用自己的 FSDP worker (`fsdp_workers_oapl.py`)，它会初始化 `DataParallelOAPLActor` 而非标准 PPO actor。

---

## `RayOAPLTrainer` 类

文件：`verl/trainer/oapl/ray_trainer.py:189`

继承自 `RayPPOTrainer`，主要覆写了 `init_workers()` 和 `fit()`。

### `init_workers()`

初始化分布式训练 worker（`ray_trainer.py:194-280`）：

1. **检查 precomputed values** — 如果 `data.use_precomputed_values=True`，禁用 critic worker
2. **创建 resource pool** — Ray 资源管理
3. **创建 worker 类映射**：
   - `actor_rollout`：Actor + Rollout（hybrid engine，共享 GPU）
   - `critic`：仅当 `use_critic=True` 时创建
   - `ref`：Reference policy（当 `use_kl_loss=True` 或 `use_kl_in_reward=True` 时）
   - `rm`：Reward model（当 `reward_model.enable=True` 时）
4. **使用 `create_colocated_worker_cls()`** — 将同一 resource pool 上的 worker 合并部署
5. **按顺序初始化** — Critic → Ref → RM → Actor/Rollout（actor 最后，让 vLLM 更好地估计 KV cache 内存）

---

## `fit()` — 主训练循环

文件：`ray_trainer.py:281-569`

### 整体结构

```
初始化 Logger（wandb/console）
加载 checkpoint
可选：训练前验证
for epoch in total_epochs:
    for batch in train_dataloader:
        === 一个训练步骤 ===
        1. 生成或加载 responses
        2. 计算 response mask
        3. 计算奖励
        4. 计算 old log-probs（当前策略）
        5. 计算 reference log-probs
        6. 计算 V* 和优势
        7. 更新 actor
        8. 验证和保存
        === 步骤结束 ===
```

### 步骤详解

> 注意：下面的步骤编号反映逻辑分组，实际代码中 old log-probs（步骤 4）在 reference log-probs（步骤 5）之前计算。

#### 步骤 1：生成或加载 Responses

**在线模式** (`data.run_offline=False`)：

```python
gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
batch = batch.repeat(repeat_times=rollout_n, interleave=True)
batch = batch.union(gen_batch_output)
```

使用 vLLM/SGLang 推理引擎生成 responses。

**离线模式** (`data.run_offline=True`)：

```python
offline_responses = batch.batch.pop("offline_response")
# 构建 combined input_ids = [prompt | response]
# 创建 attention_mask 和 position_ids
gen_batch_output = DataProto(batch=TensorDict({...}))
batch = batch.union(gen_batch_output)
```

从预存的 Parquet 数据加载 responses，跳过推理引擎生成。

#### 步骤 2：计算 Response Mask

```python
batch.batch["response_mask"] = compute_response_mask(batch)
```

标识哪些 token 是有效的 response token（排除 padding 和 prompt）。

#### 步骤 3：计算奖励

```python
# 离线模式 + 预计算奖励
if self.config.data.run_offline and "precomputed_reward" in batch.batch:
    reward_tensor, _ = add_precomputed_rewards(batch)
else:
    # 模型评分（可选）
    if self.use_rm:
        reward_tensor = self.rm_wg.compute_rm_score(batch)
    # 规则奖励
    reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
```

`add_precomputed_rewards()` (`ray_trainer.py:123-133`) 将预计算的标量奖励放到 response 最后一个有效 token 的位置。

#### 步骤 4：计算 Old Log-Probs

```python
old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
batch = batch.union(old_log_prob)
```

使用当前策略计算 log-probs 和 entropy。同时计算 entropy 并记录到 `actor/entropy` 指标。

#### 步骤 5：计算 Reference Log-Probs

```python
if self.use_reference_policy:
    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
    batch = batch.union(ref_log_prob)
```

使用 reference policy worker 计算 π_vllm 的 log-probs。

#### 步骤 6：计算 V* 和优势

```python
assert not self.use_critic  # OAPL 不使用学习的 critic
response_rewards = batch.batch.pop("response_rewards")
beta = self.config.critic.beta1

if self.config.critic.convert_to_v_star:
    values = torch.exp(response_rewards / beta)
    values = beta * torch.log(values.mean(dim=-1))     # V̂* = β₁·ln(mean(exp(r/β₁)))
else:
    values = torch.mean(response_rewards, dim=-1)       # 简单平均

batch.batch["values"] = values  # (batch_size,)
```

`response_rewards` 的 shape 是 `(batch_size, G)`，包含同一 prompt 的 G 个 rollout 的奖励。

#### 步骤 7：更新 Actor

```python
if self.config.trainer.critic_warmup <= self.global_steps:
    actor_output = self.actor_rollout_wg.update_actor(batch)
    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
    metrics.update(actor_output_metrics)
```

调用 `DataParallelOAPLActor.update_policy()`（详见 [workers.md](workers.md)）。

#### 步骤 8：验证和保存

```python
# 验证
if self.val_reward_fn is not None and self.test_freq > 0:
    val_metrics = self._validate()

# 保存 checkpoint
if self.save_freq > 0:
    self._save_checkpoint()
```

---

## 重要性加权奖励

在离线模式中，训练器计算 importance-weighted rewards 用于监控：

```python
log_p = (old_log_probs * response_mask).sum(dim=-1)         # ln π(y|x)
ref_log_p = (ref_log_prob * response_mask).sum(dim=-1)       # ln π_vllm(y|x)
clipped_log_ratio = torch.clip(log_p - ref_log_p, max=5.0)  # clipped ln(π/π_vllm)
iw_rewards = rewards * torch.exp(clipped_log_ratio)          # r · (π/π_vllm)
```

这个指标反映了当前策略下的期望奖励估计（通过重要性采样从 π_vllm 的数据转换）。

---

## 训练指标

`fit()` 中记录的关键指标：

| 指标 | 含义 |
|------|------|
| `training/global_step` | 当前全局步数 |
| `training/epoch` | 当前 epoch |
| `training/unique_problem_indices_frac` | batch 中唯一 prompt 的比例 |
| `actor/entropy` | 策略的平均熵 |
| `critic/rewards/mean,max,min` | 奖励统计 |
| `critic/values/mean,max,min` | V̂* 统计 |
| `critic/iw_rewards/mean,max,min,std` | 重要性加权奖励统计 |
| `response_length/mean,max,min` | Response 长度统计 |
| `prompt_length/mean,max,min` | Prompt 长度统计 |
| `probs/*` | Log-prob 统计（按 pos/neg reward 分组） |

Actor 更新产生的指标详见 [workers.md](workers.md)。
