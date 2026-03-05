# OAPL 算法理论

本文档详细介绍 OAPL 算法的数学基础，对应论文 [LLMs Can Learn to Reason Via Off-Policy RL](https://arxiv.org/abs/2602.19362)。

---

## 核心动机

现有 RL 后训练方法（PPO、GRPO）假设数据来自当前策略（on-policy），但实际中训练器 π 和推理引擎 π_vllm 即使权重相同也会产生不同的 log-probs（由于 batching、precision 等差异）。OAPL 不试图修复这种 off-policyness，而是将其作为算法设计的核心约束。

---

## 数学基础

### KL 正则化 RL 目标 (Eq. 1)

```
max_π  E_{x,y~π} [r(x,y)] - β·KL(π || π_vllm)
```

关键区别：KL 散度的正则化对象是 **π_vllm（推理策略）**，而非传统方法中冻结的参考策略 π_ref。

- `r(x,y)` — 奖励函数（如规则验证、模型评分）
- `β` — KL 正则化系数（代码中为 `algorithm.beta2`，默认 0.001）
- `π` — 当前训练策略
- `π_vllm` — 推理引擎策略（vLLM/SGLang 产生的策略）

### 最优策略的闭式解

给定上述目标，最优策略具有闭式解：

```
π*(y|x) ∝ π_vllm(y|x) · exp(r(x,y) / β)
```

直觉：最优策略在推理策略的基础上，按奖励的指数进行调整。高奖励的 response 被放大，低奖励的被抑制。

### 最优值函数 V*

```
V*(x) = β · ln(E_{y~π_vllm} [exp(r(x,y) / β)])
```

这是一个 log-sum-exp 形式的 soft maximum。β 控制"软硬程度"：
- β → 0：V* 趋近于最大奖励（optimistic）
- β → ∞：V* 趋近于平均奖励

### 最优优势函数 A*

```
A*(x,y) = r(x,y) - V*(x)
```

核心恒等式（连接策略比值与优势）：

```
β · ln(π*(y|x) / π_vllm(y|x)) = A*(x,y)
```

即：最优策略与推理策略的 log-ratio 乘以 β 等于最优优势。

---

## V* 估计 (Eq. 2)

从 π_vllm 采样 G 个 rollout {y₁, ..., yG}，V* 的估计量为：

```
V̂*(x) = β₁ · ln(1/G · Σᵢ exp(r(x,yᵢ) / β₁))
```

其中 β₁ 是 V* 估计的温度参数（代码中为 `critic.beta1`）。

**代码实现**（`ray_trainer.py:477-481`）：

```python
if self.config.critic.convert_to_v_star:
    values = torch.exp(response_rewards / beta)       # exp(r/β₁) for each rollout
    values = beta * torch.log(values.mean(dim=-1))    # β₁·ln(mean(exp(r/β₁)))
else:
    values = torch.mean(response_rewards, dim=-1)     # simple mean (β₁→∞)
```

- `critic.beta1` — V* 估计温度（默认 0.5）
- `critic.convert_to_v_star` — 是否使用 log-sum-exp 估计（默认 False）
- `response_rewards` — shape `(batch_size, G)`，每个 prompt 的 G 个 rollout 的奖励

---

## OAPL 损失函数 (Eq. 3)

核心思路：既然 β·ln(π*/π_vllm) = A*，训练策略 π 应该让其 log-ratio 尽量接近最优优势。这自然导出一个**平方回归**目标：

```
L(π) = Σᵢ (β · ln(π(yᵢ|x) / π_vllm(yᵢ|x)) - Â*(x,yᵢ))²
```

其中 Â*(x,y) = r(x,y) - V̂*(x) 是估计的最优优势。

**代码实现**（`core_algos.py:39-52`）：

```python
advantage = reward - values                        # Â* = r - V̂*
log_prob_ratio = log_prob_mask - ref_log_prob_mask  # ln(π/π_vllm) at sequence level
residuals = beta2 * log_prob_ratio - advantage      # β·ln(π/π_vllm) - Â*
loss = residuals**2                                 # squared regression
final_loss = loss.mean()
```

### 符号与代码对照

| 论文符号 | 代码变量 | 含义 |
|---------|---------|------|
| β (Eq. 3) | `beta2` / `algorithm.beta2` | KL 正则化系数 |
| β₁ (Eq. 2) | `critic.beta1` | V* 估计温度 |
| π(y\|x) | `log_prob` | 当前训练策略的 log-prob |
| π_vllm(y\|x) | `ref_log_prob` | 推理策略的 log-prob |
| r(x,y) | `token_level_rewards` | 奖励（token 级别，求和为 sequence reward） |
| V̂*(x) | `values` | 估计的最优值函数 |
| Â*(x,y) | `advantage` | 估计的最优优势 |
| β·ln(π/π_vllm) - Â* | `residuals` | 残差 |

---

## 与 PPO/GRPO 的对比

| 特性 | PPO | GRPO | OAPL |
|------|-----|------|------|
| 数据要求 | On-policy | On-policy | **Off-policy** |
| 损失类型 | Clipped surrogate | KL + advantage | **平方回归** |
| 重要性采样 | 有（clipped ratio） | 有 | **无** |
| Clipping | 有 | 有 | **无** |
| 策略滞后 L | ~1 step | ~1 step | **400+ steps** |
| KL 正则化对象 | π_ref (frozen) | π_ref (frozen) | **π_vllm (inference)** |
| 值函数 | 学习的 critic | 无 / group baseline | **V* 闭式解** |
| 熵保持 | 容易 collapse | 容易 collapse | **自然保持** |

### 为什么不需要重要性采样和 clipping

在 PPO 中，clipped surrogate loss 用于限制策略更新幅度，防止 on-policy 假设被破坏。OAPL 使用平方回归损失，天然具有稳定性：

1. **无需 IS ratio** — 不依赖 π/π_old 的比值，避免了高方差
2. **无需 clipping** — 平方损失是光滑的，梯度自然受控
3. **Off-policy 安全** — 正则化到 π_vllm 而非 frozen π_ref，KL 项跟踪实际推理策略

---

## Algorithm 1 伪代码：OAPL 训练循环

```
初始化策略 π、推理策略 π_vllm ← π
数据缓冲区 D ← ∅

for t = 1, 2, ..., T:
    # === 异步生成阶段 ===
    从 π_vllm 采样 batch of prompts x
    对每个 x，生成 G 个 rollout {y₁,...,yG} ~ π_vllm(·|x)
    计算奖励 r(x,yᵢ) 和 V̂*(x)
    存入缓冲区 D

    # === 训练阶段 ===
    从 D 中采样 mini-batch
    计算 π_vllm 的 log-probs（reference log-probs）
    计算 π 的 log-probs
    计算 OAPL loss: L = Σ(β·ln(π/π_vllm) - Â*)²
    更新 π

    # === 同步阶段（每 L 步） ===
    if t % L == 0:
        π_vllm ← π（同步推理引擎权重）
        D ← ∅（清空缓冲区）
```

在离线模式（`data.run_offline=True`）中，rollout 阶段被跳过，直接使用预存的 Parquet 数据。

---

## 超参数说明

| 参数 | 论文符号 | 默认值 | 说明 |
|------|---------|--------|------|
| `algorithm.beta2` | β | 0.001 | KL 正则化系数。控制策略偏离推理策略的代价 |
| `critic.beta1` | β₁ | 0.5 | V* 估计温度。越小越趋向 max reward |
| `critic.convert_to_v_star` | — | False | 是否使用 log-sum-exp 估计 V*（True 时启用 Eq. 2） |
| Policy lag L | L | ~400 steps | 推理策略同步间隔。OAPL 支持极长滞后 |
| `actor_rollout_ref.rollout.n` | G | 1 | 每个 prompt 的 rollout 数量（用于 V* 估计） |
| `actor_rollout_ref.actor.ppo_epochs` | — | 1 | 每个 batch 的训练 epoch 数 |
| `actor_rollout_ref.actor.use_kl_loss` | — | True | 是否使用额外的 KL loss（可与 OAPL loss 叠加） |
