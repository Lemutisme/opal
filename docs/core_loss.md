# 核心损失函数实现

本文档详细介绍 OAPL 核心损失函数的实现，以及 PPO baseline 中的优势估计器和工具函数。

---

## OAPL 损失函数

### `compute_policy_loss()` 逐行解析

文件：`verl/trainer/oapl/core_algos.py:19-53`

```python
def compute_policy_loss(
    response_mask: torch.Tensor,    # (bsz, response_length) — 有效 token 的 mask
    ref_log_prob: torch.Tensor,     # (bsz, response_length) — π_vllm 的 token 级 log-prob
    log_prob: torch.Tensor,         # (bsz, response_length) — π 的 token 级 log-prob
    values: torch.Tensor,           # (bsz,) — V̂*(x)，估计的最优值函数
    token_level_rewards: torch.Tensor,  # (bsz, response_length) — token 级奖励
    beta2: float = 1e-3,            # β，KL 正则化系数
) -> tuple[...]:
```

#### 第一部分：KL 散度计算（用于监控，非训练）

```python
forward_kl = ref_log_prob - log_prob                              # D_KL(π_vllm || π)
forward_kl = verl_F.masked_mean(forward_kl, response_mask)       # token 级平均

reverse_kl = log_prob - ref_log_prob                              # D_KL(π || π_vllm)
is_ratio = torch.exp(log_prob - ref_log_prob)                     # π/π_vllm
reverse_kl = verl_F.masked_mean(is_ratio * reverse_kl, response_mask)  # IS 加权
```

这些 KL 值仅用于指标监控，不参与损失计算。

#### 第二部分：Sequence 级 log-prob

```python
ref_log_prob_mask = (ref_log_prob * response_mask).sum(dim=-1)    # (bsz,) — Σ ln π_vllm(yₜ)
log_prob_mask = (log_prob * response_mask).sum(dim=-1)            # (bsz,) — Σ ln π(yₜ)
```

将 token 级 log-prob 沿 response 维度求和，得到 sequence 级 log-prob。

#### 第三部分：奖励和优势

```python
reward = (token_level_rewards * response_mask).sum(dim=-1)        # (bsz,) — sequence reward
pos_inds = reward > 0                                             # 正奖励样本索引
neg_inds = ~pos_inds                                              # 负奖励样本索引

advantage = reward - values                                        # (bsz,) — Â* = r - V̂*
```

#### 第四部分：OAPL 核心 — 平方回归损失

```python
log_prob_ratio = log_prob_mask - ref_log_prob_mask                # ln(π/π_vllm)
residuals = beta2 * log_prob_ratio - advantage                    # β·ln(π/π_vllm) - Â*
```

**residuals** 是 OAPL 的核心量。对最优策略 π*，残差为零。

```python
res_high_inds = residuals > 0     # 策略"过度补偿"的样本
res_low_inds = ~res_high_inds     # 策略"补偿不足"的样本
```

残差分解：
- `residuals > 0`：策略给该 response 分配了过多概率（相对于其优势）
- `residuals < 0`：策略给该 response 分配了过少概率

```python
loss = residuals**2                     # 平方残差
final_loss = loss.mean()                # batch 内平均
```

#### 返回值

```python
return (
    final_loss,           # 总损失（用于反向传播）
    loss[pos_inds],       # 正奖励样本的损失
    loss[neg_inds],       # 负奖励样本的损失
    advantage,            # 所有样本的优势
    pos_advantage,        # 正奖励样本的优势
    neg_advantage,        # 负奖励样本的优势
    residuals,            # 所有残差
    pos_residuals,        # 正奖励样本的残差
    neg_residuals,        # 负奖励样本的残差
    res_high_residuals,   # 高残差（>0）
    res_low_residuals,    # 低残差（<0）
)
```

### Tensor 形状总结

| 变量 | 形状 | 说明 |
|------|------|------|
| `response_mask` | `(bsz, response_length)` | 有效 response token 的 binary mask |
| `ref_log_prob` | `(bsz, response_length)` | π_vllm 的 token 级 log-prob |
| `log_prob` | `(bsz, response_length)` | π 的 token 级 log-prob |
| `values` | `(bsz,)` | V̂*(x) |
| `token_level_rewards` | `(bsz, response_length)` | token 级奖励（通常只有最后一个非零） |
| `reward` | `(bsz,)` | sequence 级奖励（token reward 求和） |
| `advantage` | `(bsz,)` | Â* = r - V̂* |
| `log_prob_ratio` | `(bsz,)` | sequence 级 ln(π/π_vllm) |
| `residuals` | `(bsz,)` | β·ln(π/π_vllm) - Â* |
| `loss` | `(bsz,)` | residuals² |
| `final_loss` | 标量 | loss.mean() |

---

## PPO Baseline 算法

文件：`verl/trainer/ppo/core_algos.py`

### 优势估计器

VeRL 使用注册表模式管理优势估计器。通过 `@register_adv_est` 装饰器注册，运行时通过 `get_adv_estimator_fn()` 获取。

#### 可用的优势估计器

| 名称 | 函数 | 说明 |
|------|------|------|
| `gae` | `compute_gae_advantage_return()` | Generalized Advantage Estimation，需要 token 级 critic |
| `grpo` | `compute_grpo_outcome_advantage()` | Group Relative Policy Optimization，按 prompt 分组标准化 |
| `reinforce_plus_plus` | `compute_reinforce_plus_plus_outcome_advantage()` | REINFORCE++ with whitening |
| `reinforce_plus_plus_baseline` | `compute_reinforce_plus_plus_baseline_outcome_advantage()` | RF++ with group baseline |
| `rloo` | `compute_rloo_outcome_advantage()` | RLOO (leave-one-out baseline) |
| `remax` | `compute_remax_outcome_advantage()` | ReMax with explicit baseline |
| `opo` | `compute_opo_outcome_advantage()` | OPO (length-weighted baseline) |
| `grpo_passk` | `compute_grpo_passk_outcome_advantage()` | Pass@k 专用 GRPO 变体 |

注意：OAPL **不使用**这些优势估计器。OAPL 的优势直接通过 `A* = r - V*` 计算。

### PPO Clipped Loss

`compute_policy_loss()` (PPO 版本，`core_algos.py:524-585`)：

```python
ratio = exp(log_prob - old_log_prob)                              # π/π_old
pg_losses1 = -advantages * ratio                                   # 标准 surrogate
pg_losses2 = -advantages * clamp(ratio, 1-ε, 1+ε)                # clipped surrogate
pg_losses = max(pg_losses1, pg_losses2)                           # 取较大值（保守更新）
```

支持 Dual-clip PPO（`clip_ratio_c` 参数）用于负优势的下界截断。

### 损失聚合

`agg_loss()` (`core_algos.py:488-521`) 支持多种聚合模式：

| 模式 | 计算方式 |
|------|---------|
| `token-mean` | 对所有有效 token 取平均 |
| `seq-mean-token-sum` | 每个序列的 token loss 求和，再对序列取平均 |
| `seq-mean-token-mean` | 每个序列的 token loss 平均，再对序列取平均 |
| `seq-mean-token-sum-norm` | Dr.GRPO 风格的标准化 |

### KL Penalty

`kl_penalty()` (`core_algos.py:640-673`) 支持多种 KL 估计方式：

| 类型 | 公式 | 说明 |
|------|------|------|
| `kl` / `k1` | `log_prob - ref_log_prob` | 标准 KL 估计 |
| `abs` | `\|log_prob - ref_log_prob\|` | 绝对值 |
| `mse` / `k2` | `0.5 * (log_prob - ref_log_prob)²` | 均方误差 |
| `low_var_kl` / `k3` | `exp(ref-log) - (ref-log) - 1` | 低方差 KL 近似 |

---

## 工具函数

文件：`verl/utils/torch_functional.py`

### `masked_mean(values, mask, axis=None)`

对 mask 选中的元素计算平均值：

```python
return (values * mask).sum(axis=axis) / (mask.sum(axis=axis) + 1e-8)
```

在 OAPL 中大量使用，用于计算有效 token 上的平均值。

### `logprobs_from_logits(logits, labels)`

从模型输出的 logits 计算目标 token 的 log-prob：

```python
# 优先使用 Flash-Attention 的高效实现
# 否则使用 log-softmax + gather
log_prob = log_softmax(logits)[labels]
```

支持三种后端：Flash-Attention cross-entropy、NPU cross-entropy、标准 PyTorch。

### `entropy_from_logits(logits)`

计算 softmax 分布的信息熵：

```python
pd = softmax(logits)
entropy = logsumexp(logits) - sum(pd * logits)
```

### `masked_whiten(values, mask, shift_mean=True)`

对 mask 选中的元素进行白化（标准化到零均值单位方差）：

```python
mean, var = masked_mean(values, mask), masked_var(values, mask)
whitened = (values - mean) * rsqrt(var + 1e-8)
```

PPO 的优势估计器（GAE、REINFORCE++）使用此函数标准化优势值。
