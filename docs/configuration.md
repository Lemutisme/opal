# 配置参考

本文档详细介绍 OAPL 的配置系统和所有可用参数。

---

## Hydra 配置系统

OAPL 使用 [Hydra](https://hydra.cc/) 进行配置管理：

- 默认配置文件：`verl/trainer/config/oapl_trainer.yaml`
- 入口装饰器：`@hydra.main(config_path="config", config_name="oapl_trainer")`
- 支持命令行覆盖：`python -m verl.trainer.main_oapl key=value`
- 支持变量引用：`${algorithm.beta2}` 引用其他配置值

---

## OAPL 专用参数

以下参数是 OAPL 算法特有的，区别于标准 PPO：

### 核心算法参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `algorithm.beta2` | `0.001` | KL 正则化系数 β。控制策略偏离推理策略的代价。值越大，策略越保守 |
| `critic.beta1` | `0.5` | V* 估计温度 β₁。值越小越趋向 max reward（optimistic），越大越趋向 mean reward |
| `critic.convert_to_v_star` | `False` | 是否使用 log-sum-exp 公式估计 V*（Eq. 2）。`False` 时使用简单平均 |
| `actor_rollout_ref.actor.beta2` | `${algorithm.beta2}` | Actor 内部使用的 β 值（自动引用全局设置） |

### 离线训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `data.run_offline` | `False` | 是否使用预存的离线 responses（跳过 rollout 生成） |
| `data.use_precomputed_values` | `False` | 是否使用预计算的 V* 值（此时不需要 critic worker） |

---

## 配置区块详解

### `data` — 数据配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `train_files` | — | 训练数据 Parquet 文件路径 |
| `val_files` | — | 验证数据 Parquet 文件路径 |
| `train_batch_size` | `1024` | 每个训练迭代的样本数 |
| `max_prompt_length` | `512` | 最大 prompt 长度（左 padding） |
| `max_response_length` | `512` | 最大 response 长度 |
| `shuffle` | `True` | 是否打乱训练数据 |
| `seed` | `42` | 随机种子 |
| `prompt_key` | `prompt` | 数据集中 prompt 字段名 |
| `reward_fn_key` | `data_source` | 用于选择奖励函数的字段 |
| `truncation` | `error` | 超长处理：`error`/`left`/`right` |
| `filter_overlong_prompts` | `False` | 是否过滤超长 prompt |
| `tokenizer_path` | `null` | Tokenizer 路径（默认使用模型路径） |
| `tokenizer_model_max_length` | `null` | Tokenizer 最大长度覆盖 |
| `trust_remote_code` | `True` | 是否信任远程代码 |

### `actor_rollout_ref.model` — 模型配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `path` | — | HuggingFace 模型路径 |
| `enable_gradient_checkpointing` | `True` | 启用梯度 checkpoint |
| `use_remove_padding` | `False` | 移除 padding 优化 |
| `lora_rank` | `0` | LoRA rank（>0 启用 LoRA） |
| `lora_alpha` | `16` | LoRA 缩放因子 |
| `target_modules` | `all-linear` | LoRA 目标模块 |
| `use_liger` | `False` | 使用 Liger 线性层融合 |
| `trust_remote_code` | `True` | 信任远程代码 |

### `actor_rollout_ref.actor` — Actor 训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `strategy` | `fsdp` | 分布式策略：`fsdp`/`fsdp2`/`megatron` |
| `beta2` | `${algorithm.beta2}` | OAPL 的 β 系数 |
| `ppo_mini_batch_size` | `256` | Mini-batch 大小 |
| `ppo_micro_batch_size_per_gpu` | `null` | 每 GPU micro-batch 大小 |
| `use_dynamic_bsz` | `False` | 动态 batch size |
| `ppo_max_token_len_per_gpu` | `16384` | 动态 batch 时每 GPU 最大 token 数 |
| `ppo_epochs` | `1` | 每个 batch 的训练轮数 |
| `grad_clip` | `1.0` | 梯度裁剪 |
| `entropy_coeff` | `0` | 熵正则化系数 |
| `use_kl_loss` | `True` | 是否使用额外 KL 损失 |
| `kl_loss_coef` | `0.0` | KL 损失系数（0.0 = 禁用） |
| `kl_loss_type` | `kl` | KL 类型：`kl`(k1)/`abs`/`mse`(k2)/`low_var_kl`(k3)/`full` |
| `loss_agg_mode` | `token-mean` | 损失聚合模式 |
| `use_torch_compile` | `True` | 使用 `torch.compile()` |

### `actor_rollout_ref.actor.optim` — 优化器配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `optimizer_type` | `adamw` | 优化器类型 |
| `lr` | `1e-6` | 学习率 |
| `beta1` | `0.9` | Adam β₁ |
| `beta2` | `0.999` | Adam β₂ |
| `eps` | `1e-8` | Adam ε |
| `weight_decay` | `0.01` | 权重衰减 |
| `warmup_style` | `constant` | Warmup 模式：`constant`/`cosine` |
| `lr_warmup_steps_ratio` | `0.0` | Warmup 步数比例 |
| `min_lr_ratio` | `0.0` | Cosine schedule 最小 LR 比例 |

### `actor_rollout_ref.rollout` — Rollout 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `name` | `vllm` | 推理引擎：`vllm`/`sglang`/`hf` |
| `mode` | `sync` | 模式：`sync`/`async` |
| `temperature` | `1.0` | 采样温度 |
| `top_p` | `1` | Top-p 采样 |
| `n` | `1` | 每个 prompt 的 rollout 数 |
| `tensor_model_parallel_size` | `1` | vLLM TP 大小 |
| `gpu_memory_utilization` | `0.5` | GPU 内存利用率 |
| `enforce_eager` | `True` | 禁用 CUDA graph |
| `free_cache_engine` | `True` | 生成后释放 KV cache |
| `max_num_batched_tokens` | `8192` | 最大 batched tokens |
| `enable_chunked_prefill` | `True` | 启用 chunked prefill |

### `critic` — Critic 配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `beta1` | `0.5` | V* 估计温度 |
| `convert_to_v_star` | `False` | 是否使用 log-sum-exp 估计 V* |
| `rollout_n` | `${actor_rollout_ref.rollout.n}` | Rollout 数量 |
| `model.path` | — | Critic 模型路径（OAPL 中通常不需要单独的 critic 模型） |

### `algorithm` — 算法全局配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `beta2` | `0.001` | KL 正则化系数（全局） |
| `gamma` | `1.0` | 折扣因子 |
| `lam` | `1.0` | GAE 的 λ |
| `adv_estimator` | `gae` | 优势估计器（OAPL 不使用） |
| `use_kl_in_reward` | `False` | 是否在奖励中加入 KL penalty |
| `kl_penalty` | `kl` | KL penalty 类型 |
| `kl_ctrl.type` | `fixed` | KL 控制类型 |
| `kl_ctrl.kl_coef` | `0.0` | KL 系数（OAPL 中设为 0） |

### `trainer` — 训练器配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `total_epochs` | `30` | 总训练 epoch 数 |
| `nnodes` | `1` | 节点数 |
| `n_gpus_per_node` | `4` | 每节点 GPU 数 |
| `balance_batch` | `True` | 跨 DP rank 平衡 token 数 |
| `save_freq` | `-1` | Checkpoint 保存频率（`-1` 禁用，`epoch` 每 epoch 保存） |
| `test_freq` | `-1` | 验证频率 |
| `critic_warmup` | `0` | Critic 预热步数 |
| `val_before_train` | `True` | 训练前是否验证 |
| `resume_mode` | `auto` | 恢复模式：`auto`/`disable`/`resume_path` |
| `project_name` | `verl_examples` | 实验项目名（wandb） |
| `experiment_name` | `gsm8k` | 实验名称 |
| `logger` | `[console, wandb]` | 日志后端 |

### `reward_model` — 奖励模型配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `enable` | `False` | 是否启用模型打分（OAPL 通常用规则奖励） |
| `reward_manager` | `naive` | 奖励管理器类型 |
| `launch_reward_fn_async` | `False` | 异步计算奖励 |

---

## 训练命令示例

### 完整命令解析

以 `scripts/oapl_deepcoder_offline.sh` 为例：

```bash
python -m verl.trainer.main_oapl \
    # === 离线训练模式 ===
    data.run_offline=True \                          # 使用预存 responses
    data.use_precomputed_values=True \               # 使用预计算 V*

    # === 算法参数 ===
    algorithm.beta2=0.001 \                          # KL 正则化系数 β
    critic.convert_to_v_star=True \                  # 使用 log-sum-exp V* 估计
    critic.beta1=1.0 \                               # V* 估计温度 β₁

    # === 数据 ===
    data.train_files="['path/to/train.parquet']" \
    data.val_files="['path/to/test.parquet']" \
    data.train_batch_size=256 \
    data.max_prompt_length=4096 \
    data.max_response_length=32000 \
    data.seed=42 \

    # === 模型 ===
    actor_rollout_ref.model.path=deepseek-ai/DeepSeek-R1-Distill-Qwen-14B \

    # === 优化器 ===
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.optimizer_type=decoupled_adamw \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.05 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.02 \

    # === Rollout ===
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \

    # === 训练 ===
    trainer.total_epochs=4 \
    trainer.save_freq=epoch \
    trainer.test_freq=epoch \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1
```

### 关键参数组合

#### 离线训练（推荐）

```bash
data.run_offline=True
data.use_precomputed_values=True
critic.convert_to_v_star=True
critic.beta1=1.0
```

使用预生成的 responses 和预计算的奖励/V* 值，无需 rollout 生成。

#### 在线训练

```bash
data.run_offline=False
data.use_precomputed_values=False
actor_rollout_ref.rollout.n=8            # 每 prompt 8 个 rollout
critic.convert_to_v_star=True
critic.beta1=0.5
```

实时生成 responses 并计算奖励。

#### 多节点训练

```bash
trainer.nnodes=4
trainer.n_gpus_per_node=8
ray_init.address=head_node_ip:6379       # Ray head 节点地址
```
