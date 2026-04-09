# OAPL 论文与代码一一对照 Walkthrough

本文档把 OAPL 论文 `/workspace/docs/off_policy.pdf` 和当前仓库实现逐段对齐，目标不是只解释“算法大意”，而是回答下面这些更具体的问题：

- 论文里的 `π`、`π_inference`、`V*`、`A*` 在代码里分别是什么？
- 一次训练 step 到底先做什么、后做什么？
- online、offline、off-policy 在当前实现里分别是什么意思？
- 为什么论文强调 KL 要对 `π_inference`，而代码里实际用的是谁？
- 当前仓库实现和论文 Algorithm 1 哪些地方一致，哪些地方不完全一致？

如果你只想先抓主线，可以先读：

1. “一句话理解 OAPL”
2. “论文符号 -> 代码变量”
3. “一次训练 step 的代码路径”
4. “`π_inference` / KL 应该怎么理解”
5. “论文与当前实现的差异”

---

## 一句话理解 OAPL

OAPL 的核心不是 PPO/GRPO 风格的 on-policy policy gradient，而是把策略优化改写成一个平方回归问题：

```text
beta2 * log( pi(y|x) / pi_inference(y|x) )  ~=  r(x, y) - V*(x)
```

也就是说，当前策略 `pi` 不再直接通过 importance sampling ratio 或 clipping 去“近似 on-policy”，而是直接学习一个满足 KL-regularized RL 闭式解的目标策略。

论文第 3 节给出的关键链条是：

```text
max_pi  E[r(x,y)] - beta KL(pi || pi_inference)

pi*(y|x) ∝ pi_inference(y|x) * exp(r(x,y)/beta)

beta * log(pi*(y|x) / pi_inference(y|x)) = r(x,y) - V*(x)
```

代码里真正实现这个式子的地方在：

- `verl/trainer/oapl/core_algos.py:19-53`
- `verl/trainer/oapl/ray_trainer.py:503-513`
- `verl/workers/actor/dp_actor_oapl.py:115-122`

---

## 先建立整体心智模型

OAPL 在论文里有三个层次：

1. 理论层  
   把 trainer 和 inference engine 的不一致，建模成对 `pi_inference` 的 KL 正则化 RL。

2. 损失层  
   通过闭式解把 RL 目标变成平方回归损失：
   `L = (beta2 * log(pi/pi_inference) - (r - V*))^2`

3. 系统层  
   用 lagged inference policy 产生数据，trainer 用这些 off-policy 数据反复更新；每隔 `L` 步再同步 inference policy。

当前仓库对这三层的支持程度不同：

- 对“损失层”的实现最完整。
- 对“offline off-policy 数据训练”支持最完整。
- 对“论文里显式的长 `L` 步 lagged online inference”并没有完整照搬进主训练循环。

这点后面会专门展开。

---

## 论文符号 -> 代码变量

| 论文符号 | 含义 | 代码里的对象 | 位置 |
|---------|------|-------------|------|
| `pi` | 当前训练策略 | actor 当前前向出来的 `log_prob` / `old_log_probs` | `verl/workers/actor/dp_actor_oapl.py:112`, `verl/trainer/oapl/ray_trainer.py:452-460` |
| `pi_inference` / `pi_vllm` | 生成数据的 inference policy | 论文语义上应对应 behavior/inference policy；当前实现里 loss 用的是 `ref_log_prob` | `verl/trainer/oapl/core_algos.py:21`, `verl/trainer/oapl/ray_trainer.py:486-493` |
| `r(x,y)` | 单条 response 的 reward | `token_level_rewards.sum(-1)`；offline 时来自 `precomputed_reward` | `verl/trainer/oapl/core_algos.py:35`, `verl/trainer/oapl/ray_trainer.py:123-133` |
| `G` | 同一 prompt 的 rollout 数 | `actor_rollout_ref.rollout.n` | `verl/trainer/config/oapl_trainer.yaml:495-496` |
| `V*(x)` | 最优 soft value | `values` | `verl/trainer/oapl/ray_trainer.py:503-513` |
| `\hat{V}*(x)` | `V*` 的估计 | 由 `response_rewards` 经过 mean 或 log-sum-exp 得到的 `values` | `verl/trainer/oapl/ray_trainer.py:506-513` |
| `A*(x,y)` | 最优优势 | `advantage = reward - values` | `verl/trainer/oapl/core_algos.py:39` |
| `beta1` | Eq.2 中 `V*` 估计温度 | `critic.beta1` | `verl/trainer/config/oapl_trainer.yaml:501-505` |
| `beta2` | Eq.3 中回归强度 / KL 系数 | `algorithm.beta2` -> `actor.beta2` | `verl/trainer/config/oapl_trainer.yaml:153-156`, `760-763` |
| `log(pi/pi_inference)` | 策略比值 | `log_prob_mask - ref_log_prob_mask` | `verl/trainer/oapl/core_algos.py:32-42` |
| behavior policy 的序列 log-prob | 数据真正来自谁 | online rollout 时是 `rollout_log_probs`，但当前 OAPL loss 没直接用它 | `verl/workers/rollout/vllm_rollout/vllm_rollout.py:280-286`, `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py:340-346` |

有两个很重要的变量名陷阱：

1. `old_log_probs` 在 OAPL 里不是 PPO 意义上的“旧策略”；它是“当前 actor 重新计算出来的当前策略 log-prob”。
2. `ref_log_prob` 在论文语义上应该是 `pi_inference`，但当前实现里默认来自单独的 `RefPolicy` worker，不一定等于 rollout engine 当下的真实行为策略。

---

## 论文公式如何落到代码

## Eq.1: KL-regularized RL 目标

论文第 3 节先定义：

```text
max_pi E[r(x,y)] - beta KL(pi || pi_inference)
```

这一步在代码里不是以“单独一项 KL penalty”出现的，而是已经被消化进后面的平方回归目标里了。

代码上最接近 Eq.1 的对象是：

- `algorithm.beta2` / `actor.beta2`
- `ref_log_prob`
- `log_prob`

对应配置和实现位置：

- `verl/trainer/config/oapl_trainer.yaml:153-156`
- `verl/trainer/config/oapl_trainer.yaml:760-772`
- `verl/trainer/oapl/core_algos.py:21-25`

论文强调 KL 正则化对象是 `pi_inference`，不是传统 PPO/GRPO 里的 frozen `pi_ref`。这点在理论上非常关键，因为后面的闭式解严格依赖于“基准分布就是生成数据的行为策略”。

---

## Eq.2: `V*` 的估计

论文给出：

```text
V*(x) = beta * log E_{y ~ pi_inference}[exp(r/beta)]
```

采样实现版为：

```text
V_hat(x) = beta1 * log( mean_i exp(r_i / beta1) )
```

代码对应：

- `response_rewards` 是同一 prompt 的 `G` 个 rollout 的 reward 组
- `values` 是 `V_hat(x)`

实现位置：

- `verl/trainer/oapl/ray_trainer.py:506-513`

具体逻辑：

```python
response_rewards = batch.batch.pop("response_rewards")
beta = self.config.critic.beta1
if self.config.critic.convert_to_v_star:
    values = torch.exp(response_rewards / beta)
    values = beta * torch.log(values.mean(dim=-1))
else:
    values = torch.mean(response_rewards, dim=-1)
```

这里有两个模式：

- `critic.convert_to_v_star=True`  
  真正按论文 Eq.2 走 log-sum-exp 估计。

- `critic.convert_to_v_star=False`  
  退化为简单平均 reward。

论文实验和仓库脚本通常都开 `convert_to_v_star=True`，比如：

- `scripts/oapl_deepcoder_offline.sh:95-96`
- `scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh:170-171`

---

## Eq.3: OAPL 的平方回归损失

论文的核心训练目标是：

```text
min_pi  Σ ( beta2 * log(pi(y|x) / pi_inference(y|x)) - (r(x,y) - V_hat(x)) )^2
```

代码一一对应在 `verl/trainer/oapl/core_algos.py:19-53`：

```python
ref_log_prob_mask = (ref_log_prob * response_mask).sum(dim=-1)
log_prob_mask = (log_prob * response_mask).sum(dim=-1)
reward = (token_level_rewards * response_mask).sum(dim=-1)
advantage = reward - values
log_prob_ratio = log_prob_mask - ref_log_prob_mask
residuals = beta2 * log_prob_ratio - advantage
loss = residuals**2
final_loss = loss.mean()
```

这里的关键点有三个：

1. 用的是 sequence-level log-ratio  
   先把 response token 上的 log-prob 求和，再做 `log(pi/pi_inference)`。

2. reward 也是 sequence-level  
   `token_level_rewards` 通常只有最后一个有效 token 非零，但代码统一通过 sum 得到序列 reward。

3. OAPL 的主损失不是额外 KL loss  
   KL 已经以 `beta2 * log_prob_ratio` 的形式进入主目标。

---

## 一次训练 step 的代码路径

如果你想从入口一路顺着读代码，最推荐的路径是：

1. `verl/trainer/main_oapl.py`
2. `verl/trainer/oapl/ray_trainer.py`
3. `verl/workers/actor/dp_actor_oapl.py`
4. `verl/trainer/oapl/core_algos.py`

### 入口：`main_oapl.py`

训练入口在：

- `verl/trainer/main_oapl.py:23-36`
- `verl/trainer/main_oapl.py:135-200`

它做的事情是：

1. 初始化 Ray。
2. 根据策略后端选 worker 类。
3. 如果开启 `actor.use_kl_loss` 或 `algorithm.use_kl_in_reward`，就额外创建 `RefPolicy` worker。
4. 创建 dataset、trainer、workers。
5. 调用 `trainer.fit()`。

一个对理解 OAPL 很重要的细节是：

```python
if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
    role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
```

也就是说，当前实现里 OAPL 想拿到 `ref_log_prob`，默认是借助 `use_kl_loss=True` 这个开关来触发 `RefPolicy` worker 的创建，而不是因为 OAPL loss 自己有独立的配置入口。

默认配置正是这样：

- `use_kl_loss=True`，见 `verl/trainer/config/oapl_trainer.yaml:197-204`
- `kl_loss_coef=0.0`，说明这个额外 KL loss 默认不参与优化，只是为了把 ref worker 带起来

---

### Trainer：`RayOAPLTrainer.fit()`

主训练循环在：

- `verl/trainer/oapl/ray_trainer.py:301-560`

每个 step 的逻辑可以概括成：

1. 取一批 prompt。
2. online 时 rollout；offline 时读取离线 response。
3. 计算 reward。
4. 重新计算当前 actor 的 log-prob。
5. 计算 `ref_log_prob`。
6. 组装 `response_rewards` 并计算 `values = V_hat*`。
7. 调 actor 做 OAPL loss 更新。

关键代码位置如下：

| 步骤 | 代码位置 | 作用 |
|------|----------|------|
| online rollout | `verl/trainer/oapl/ray_trainer.py:375-389` | 从 rollout engine 生成 response |
| offline response 拼接 | `verl/trainer/oapl/ray_trainer.py:390-423` | 用 parquet 中的 `offline_response` 构造训练样本 |
| reward 计算 | `verl/trainer/oapl/ray_trainer.py:436-448` | 规则 reward 或预计算 reward |
| 当前 actor log-prob | `verl/trainer/oapl/ray_trainer.py:450-460` | 计算 `old_log_probs` |
| rollout vs actor prob 差异监控 | `verl/trainer/oapl/ray_trainer.py:461-484` | 只做监控，不进 loss |
| ref log-prob | `verl/trainer/oapl/ray_trainer.py:486-493` | 计算 `ref_log_prob` |
| online 的 `response_rewards` 组装 | `verl/trainer/oapl/ray_trainer.py:494-502` | 按 uid 把同 prompt 的多个 rollout 奖励拼组 |
| `V*` 估计 | `verl/trainer/oapl/ray_trainer.py:503-513` | 由 `response_rewards` 得到 `values` |
| offline importance-weighted reward 监控 | `verl/trainer/oapl/ray_trainer.py:540-544` | 只做监控 |
| actor 更新 | `verl/trainer/oapl/ray_trainer.py:546-552` | 调 `update_actor()` |

---

### Actor：`DataParallelOAPLActor.update_policy()`

actor 更新逻辑在：

- `verl/workers/actor/dp_actor_oapl.py:36-213`

真正和论文 Eq.3 对上的核心片段是：

```python
entropy, log_prob = self._forward_micro_batch(...)
pg_loss, ... = core_algos.compute_policy_loss(
    response_mask=response_mask,
    ref_log_prob=ref_log_prob,
    log_prob=log_prob,
    beta2=self.config.beta2,
    values=values,
    token_level_rewards=rewards,
)
```

然后再可选叠加两类辅助项：

1. entropy regularization  
   `dp_actor_oapl.py:176-182`

2. 额外 KL loss  
   `dp_actor_oapl.py:184-192`

但默认 `kl_loss_coef=0.0`，所以一般只有 OAPL 主损失在起作用。

---

## online 模式怎么走

online 模式由：

- `data.run_offline=False`

触发。单卡示例脚本是：

- `scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh`

当你传 `-online true` 时，脚本会设置：

- `RUN_OFFLINE=false`
- `ROLLOUT_N=4`

见：

- `scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh:90-105`
- `scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh:122-179`

online 路径的核心数据流是：

1. `generate_sequences(gen_batch)` 生成 `responses`
2. 用 `uid` 把同一个 prompt 的 `G` 个 rollout 绑在一起
3. 用 `build_online_response_rewards()` 生成 shape 为 `(bsz, G)` 的 `response_rewards`
4. 用这些 reward 估计 `V_hat*`
5. 用单条 response 的 reward 减去 `V_hat*` 得到 `A_hat*`
6. 用当前 actor 的 `log_prob` 和 `ref_log_prob` 做 OAPL 回归

其中在线 reward 组装函数在：

- `verl/trainer/oapl/ray_trainer.py:136-153`

它强制要求同一个 `uid` 必须正好有 `rollout_n` 条 response，否则报错。

---

## offline 模式怎么走

offline 模式由：

- `data.run_offline=True`

触发。当前仓库最主要的实验脚本也都是这一条路，比如：

- `scripts/oapl_deepcoder_offline.sh`
- `scripts/oapl_deepscaler_qwen3_4b_1gpu.sh`

### offline 数据格式

offline 数据集每一行通常包含：

- `prompt`
- `response`
- `precomputed_reward`
- `response_rewards`

其中最关键的是最后两个：

- `precomputed_reward`  
  当前这一条 response 自己的 reward

- `response_rewards`  
  同一个 prompt 下整组 `G` 个 response 的 reward 列表

数据生成器就是这么写出来的：

- `verl/trainer/generate_offline_dataset.py:227-237`

### offline 数据进入训练时怎么处理

dataset loader 会把 parquet 里的文本 response 预处理成：

- `offline_response`
- `offline_response_attention_mask`
- `precomputed_reward`
- `response_rewards`

见：

- `verl/utils/dataset/rl_dataset.py:313-354`

进入 trainer 以后，offline 路径不会真的调用 rollout engine 生成新 response，而是把 prompt 和离线 response 重新拼成完整序列：

- `verl/trainer/oapl/ray_trainer.py:390-423`

reward 这一步则直接把标量 `precomputed_reward` 放到最后一个有效 response token 上：

- `verl/trainer/oapl/ray_trainer.py:123-133`
- `verl/trainer/oapl/ray_trainer.py:436-438`

因此 offline OAPL 的本质是：

1. response 和 reward 都来自历史 behavior policy 生成好的数据
2. 当前 actor 只负责对这些离线 response 重新打 log-prob
3. `response_rewards` 负责提供 group-level `V_hat*`
4. 整个训练完全可以不再依赖在线 rollout

这也是当前仓库里最接近论文 code 生成实验设定的路径。

---

## off-policy 在论文和代码里分别是什么意思

这是最容易混的地方。

### 论文里的 off-policy

论文里的 off-policy 至少有两层：

1. trainer `pi` 和 inference engine `pi_vllm` 即使同权重也会有 log-prob 不一致
2. inference engine 还可能显式 lag 在 trainer 后面很多步，也就是 Algorithm 1 的 `L`

论文第 4 页的 Algorithm 1 写的是：

1. 用 `pi_vllm` 采样并存入 buffer `D`
2. trainer 用 `D` 中数据做多次 off-policy 更新
3. 每隔 `L` 步才同步 `pi` 和 `pi_vllm`
4. 同步时清空 `D`

### 当前仓库实现里的 off-policy

当前仓库明确支持两种 off-policy：

1. inference engine 与 trainer 的实现差异  
   rollout engine 会产出自己的 `rollout_log_probs`，而 actor 会重新计算 `old_log_probs`，并记录两者差异

2. offline dataset  
   当前 batch 的 response 可能来自很久以前的模型，这种情况下天然是高度 off-policy

但当前主训练循环里没有看到论文 Algorithm 1 那种显式的：

- `L` 步同步间隔
- rollout buffer `D`
- 每 `L` 步清 buffer

更具体地说：

- online rollout 前，`generate_sequences()` 会通过 sharding manager 把 actor 权重同步到 vLLM  
  见 `verl/workers/fsdp_workers.py:646-678` 与 `verl/workers/sharding_manager/fsdp_vllm.py:103-206`

这意味着当前 online 路径更像：

- “同一轮里 actor 权重会同步到 rollout engine”
- “off-policy 主要来自 engine mismatch，而不是长时间策略滞后”

所以如果你把论文里的 “lagged inference policy” 完全等价理解成当前 repo 的默认 online 路径，会产生偏差。

---

## `pi_inference` / KL 到底应该选谁

这是理解 OAPL 最核心的问题之一。

### 理论上应该是谁

论文里 KL 选 `pi_inference` 而不是 `pi_ref`，原因很直接：

只有当基准分布就是行为策略 `mu = pi_inference` 时，才有

```text
beta * log(pi*(y|x) / mu(y|x)) = r(x,y) - V*(x)
```

这正是 OAPL 平方回归目标的来源。

如果你把基准分布换成一个和数据来源无关的 frozen `pi_ref`，那就不再是论文 Eq.1-3 的同一个问题了。

### 当前代码里实际是谁

当前 OAPL loss 使用的是 `ref_log_prob`：

- `verl/trainer/oapl/core_algos.py:21-25`
- `verl/workers/actor/dp_actor_oapl.py:105-122`

而 `ref_log_prob` 默认来自单独的 `RefPolicy` worker：

- `verl/trainer/main_oapl.py:198-200`
- `verl/trainer/oapl/ray_trainer.py:486-493`
- `verl/workers/fsdp_workers_oapl.py:132-152`
- `verl/workers/fsdp_workers.py:724-747`

这个 `RefPolicy` worker 的特点是：

1. 它从 `actor_rollout_ref.model.path` 初始化
2. 在一次训练 run 里默认不会随着 actor 更新而同步
3. 因而它本质上是一个 frozen reference / behavior model

所以，严格说：

- 当前实现里的 `ref_log_prob` 不等于“当下 rollout engine 的实时 `pi_inference`”
- 它更接近“训练开始时加载的固定 reference / behavior policy”

这点对 offline 和 online 的影响不一样。

### offline 时怎么理解最合理

offline 训练如果满足：

1. 离线数据集是由某个 checkpoint `M` 生成的
2. 训练时 `actor_rollout_ref.model.path` 也指向同一个 checkpoint `M`

那么 frozen `ref_policy` 实际上就刚好是 behavior policy。

这时：

- `ref_log_prob` 很接近论文里应有的 `pi_inference`
- 当前实现和论文语义是比较一致的

这也是为什么当前 repo 的 offline 路径最说得通。

### online 时为什么不完全等价

online rollout 时，真正生成数据的是 rollout engine；它会直接返回：

- `rollout_log_probs`

位置在：

- `verl/workers/rollout/vllm_rollout/vllm_rollout.py:280-286`
- `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py:340-346`

但这些 `rollout_log_probs` 在 trainer 里只是拿来做监控：

- `verl/trainer/oapl/ray_trainer.py:461-484`

并没有被直接送进 OAPL loss。loss 仍然使用 `ref_log_prob`。

所以当前在线实现不是“KL 对实时 `pi_inference`”，而是“主损失对 frozen ref，外加监控 rollout/actor mismatch”。

---

## 如果你想让 KL 真正对应 `pi_inference`

从论文语义出发，当前 repo 有两条更贴近原文的实现方向。

### 方案 1：offline 训练时让 `ref_policy == dataset behavior policy`

这是当前最容易做到、也最稳的方式：

1. 先用模型 `M` 生成离线数据
2. 训练时把 `actor_rollout_ref.model.path` 指到 `M`
3. 让 `ref_log_prob` 表示这个固定 behavior policy 的 log-prob

这和当前 DeepCoder 两阶段离线流程最一致。

### 方案 2：online 训练时直接把 `rollout_log_probs` 当成 `pi_inference`

因为 rollout engine 已经返回了 `rollout_log_probs`，所以更贴论文的做法其实是：

1. 直接把 `rollout_log_probs` 写入 `ref_log_prob`
2. 或者在构造 loss 时使用 `rollout_log_probs` 而不是 frozen ref worker 的输出

当前代码没有这样做，只是做了监控。

### 方案 3：保留单独 inference/ref worker，但显式做 `L` 步同步

也就是更接近论文 Algorithm 1：

1. inference worker 作为真正的 `pi_inference`
2. trainer 多步更新 actor
3. 每 `L` 步同步一次 inference worker
4. 清空 buffer

当前主训练循环里没有这套 `L + buffer` 机制。

---

## online、offline、off-policy 三者怎么区分

可以用下面这张表来记：

| 模式 | response 从哪来 | `V*` 从哪来 | 当前实现里谁近似 `pi_inference` |
|------|-----------------|------------|-------------------------------|
| online | rollout engine 当场生成 | 同一个 prompt 的 `G` 个 online reward | 论文上应是 rollout engine；当前 loss 实际用 frozen `ref_policy` |
| offline | parquet 里的 `response` | parquet 里的 `response_rewards` | 如果 `model.path` 指向数据生成模型，则 frozen `ref_policy` 很接近 behavior policy |
| off-policy | 不是一种单独模式，而是数据分布关系 | 可能来自历史 policy、不同 engine、或 lagged engine | 关键看 loss 里的分母到底是不是行为策略 |

所以：

- online != on-policy  
- offline != 一定能用 OAPL  
- 真正关键的是：训练时 loss 里的基准 log-prob 是否和数据的行为策略一致

---

## 论文与当前实现的主要差异

这里集中列出最值得注意的差异。

### 差异 1：论文是 `pi_inference`，当前 loss 默认是 frozen `ref_policy`

这是最大差异。

论文：

- 分母应是生成当前数据的 `pi_inference`

当前实现：

- 分母默认是 `ref_policy_wg.compute_ref_log_prob(batch)`
- 这个 worker 默认从 `model.path` 初始化后保持不动

offline 时这个设计合理；online 时不完全等价。

### 差异 2：论文有显式 `L` 和 buffer `D`，当前 trainer 没有

论文 Algorithm 1：

- 异步采样
- buffer 重用
- 每 `L` 步同步 inference
- 清空 buffer

当前 trainer：

- 每步直接取 dataloader batch
- online 时当场 rollout
- 没有显式 buffer
- 没有显式 `L`

### 差异 3：online rollout 会同步 actor 权重到 vLLM

这意味着当前 online 路径默认不体现论文那种“长时间 lagged inference”。

对应代码：

- `verl/workers/fsdp_workers.py:646-678`
- `verl/workers/sharding_manager/fsdp_vllm.py:103-206`

### 差异 4：`adv_estimator=gae` 在脚本里出现，但 OAPL 实际不训练 critic

默认脚本常写：

- `algorithm.adv_estimator=gae`

比如：

- `scripts/oapl_deepcoder_offline.sh:53-54`
- `scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh:126-127`

但 OAPL trainer 在 `init_workers()` 一开始就强制：

```python
self.use_critic = False
```

位置：

- `verl/trainer/oapl/ray_trainer.py:221-223`

也就是说，当前 OAPL 真正使用的是闭式 `V*` 路径，而不是 GAE critic。

### 差异 5：`data.use_precomputed_values` 配置存在，但当前 OAPL 代码路径没实际使用它

这个标志在：

- `verl/trainer/config/oapl_trainer.yaml:12-13`

脚本里也经常设：

- `scripts/oapl_deepcoder_offline.sh:50-51`
- `scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh:123-124`

但当前 OAPL 代码路径没有根据它分支；`values` 始终是从 `response_rewards` 在 trainer 里动态计算出来的。

换句话说：

- 当前实现用的是“预计算 group rewards”，不是“预计算 values”

---

## 推荐的阅读顺序

如果你接下来想继续深入，我建议按下面顺序边看边对照。

1. 先看论文第 3-5 页  
   只抓 Eq.1、Eq.2、Eq.3 和 Algorithm 1。

2. 再看 `verl/trainer/oapl/core_algos.py:19-53`  
   先把平方回归 loss 真正看懂。

3. 再看 `verl/trainer/oapl/ray_trainer.py:375-552`  
   把一次训练 step 的数据流走顺。

4. 再看 `verl/utils/dataset/rl_dataset.py:313-354` 与 `verl/trainer/generate_offline_dataset.py:227-237`  
   彻底理解 offline 数据里为什么同时有 `precomputed_reward` 和 `response_rewards`。

5. 最后看 `verl/workers/fsdp_workers.py:646-678`、`verl/workers/sharding_manager/fsdp_vllm.py:103-206`、`verl/workers/fsdp_workers.py:724-747`  
   这一步专门用来搞清 `rollout`、`ref`、`actor` 三者到底谁在什么时候代表哪个策略。

---

## 最后用一句话收束

如果你从“论文语义”来理解 OAPL，那么它是在学：

```text
让当前策略 pi 对每条 response 给出的相对概率提升，
正好等于这条 response 相对 behavior policy 的最优优势 r - V*
```

如果你从“当前仓库实现”来理解 OAPL，那么最准确的说法是：

```text
仓库完整实现了 OAPL 的平方回归损失和 offline 训练路径；
offline 时最接近论文；
online 时默认仍然监控真实 rollout policy，但 loss 用的是 frozen ref worker，
因此不完全等于论文里的实时 pi_inference 版本。
```
