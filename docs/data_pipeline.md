# 数据流水线与协议

本文档详细介绍 OAPL 训练中的数据格式、`DataProto` 协议、以及奖励计算流程。

---

## `DataProto` 协议

文件：`verl/protocol.py:201`

`DataProto` 是 VeRL 框架中模块间数据传递的标准协议。

### 结构

```python
@dataclass
class DataProto:
    batch: TensorDict = None                          # tensor 数据（基于 PyTorch TensorDict）
    non_tensor_batch: Dict = field(default_factory=dict)  # 非 tensor 数据（如字符串、图片）
    meta_info: Dict = field(default_factory=dict)         # 元信息（如温度、token ID）
```

三个组件的用途：

| 组件 | 类型 | 典型内容 |
|------|------|---------|
| `batch` | `TensorDict` | `input_ids`, `attention_mask`, `responses`, `log_probs`, `values`, `rewards` 等 |
| `non_tensor_batch` | `Dict[str, np.ndarray]` | `uid`, `raw_prompt`, `multi_modal_data` 等 |
| `meta_info` | `Dict` | `temperature`, `eos_token_id`, `pad_token_id`, `global_token_num` 等 |

### 核心操作

| 方法 | 功能 |
|------|------|
| `DataProto.from_single_dict(dict)` | 从字典创建 DataProto |
| `proto.select(batch_keys, non_tensor_keys)` | 选择指定的 key |
| `proto.pop(batch_keys, non_tensor_keys)` | 弹出指定 key 并返回新 DataProto |
| `proto.union(other)` | 合并两个 DataProto（key 不重复） |
| `proto.repeat(repeat_times, interleave)` | 重复数据（用于多 rollout） |
| `proto.chunk(n)` / `proto.split(size)` | 分割成 mini-batch |
| `proto[i]` / `proto[start:stop]` | 索引/切片 |
| `DataProto.concat([p1, p2, ...])` | 拼接多个 DataProto |

---

## 训练循环中各阶段的 Tensor 内容

### 阶段 1：数据加载后

从 `train_dataloader` 获取 `batch_dict`：

| Key | Shape | 说明 |
|-----|-------|------|
| `input_ids` | `(bsz, max_prompt_len)` | Prompt 的 token ID |
| `attention_mask` | `(bsz, max_prompt_len)` | Prompt 的 attention mask |
| `position_ids` | `(bsz, max_prompt_len)` | Position IDs |

离线模式额外包含：

| Key | Shape | 说明 |
|-----|-------|------|
| `offline_response` | `(bsz, max_response_len)` | 预生成的 response token ID |
| `offline_response_attention_mask` | `(bsz, max_response_len)` | Response 的 attention mask |
| `precomputed_reward` | `(bsz,)` | 预计算的标量奖励 |
| `response_rewards` | `(bsz, G)` | G 个 rollout 的奖励（用于 V* 估计） |

### 阶段 2：生成/加载 Response 后

`batch.union(gen_batch_output)` 后新增：

| Key | Shape | 说明 |
|-----|-------|------|
| `input_ids` | `(bsz, prompt_len + response_len)` | 完整序列 |
| `attention_mask` | `(bsz, prompt_len + response_len)` | 完整序列的 mask |
| `position_ids` | `(bsz, prompt_len + response_len)` | 完整序列的 position ID |
| `responses` | `(bsz, response_len)` | 仅 response 部分 |
| `prompts` | `(bsz, prompt_len)` | 仅 prompt 部分 |
| `response_mask` | `(bsz, response_len)` | Response 的有效 token mask |

### 阶段 3：奖励计算后

| Key | Shape | 说明 |
|-----|-------|------|
| `token_level_scores` | `(bsz, response_len)` | Token 级奖励分数 |
| `token_level_rewards` | `(bsz, response_len)` | Token 级奖励（可能含 KL penalty） |

### 阶段 4：Log-prob 计算后

| Key | Shape | 说明 |
|-----|-------|------|
| `old_log_probs` | `(bsz, response_len)` | π 的 token 级 log-prob |
| `ref_log_prob` | `(bsz, response_len)` | π_vllm 的 token 级 log-prob |

### 阶段 5：V* 计算后

| Key | Shape | 说明 |
|-----|-------|------|
| `values` | `(bsz,)` | V̂*(x) |

### 阶段 6（离线模式）：重要性加权奖励

| Key | Shape | 说明 |
|-----|-------|------|
| `importance_weighted_rewards` | `(bsz,)` | r · exp(clipped ln(π/π_vllm)) |

---

## 离线数据格式

### Parquet 文件结构

离线训练数据以 Parquet 格式存储，每行对应一个 (prompt, response) 对。

典型的列：

| 列名 | 类型 | 说明 |
|------|------|------|
| `prompt` | string / list | 原始 prompt（文本或 chat message 列表） |
| `offline_response` | list[int] | 预生成 response 的 token ID |
| `offline_response_attention_mask` | list[int] | Response 的 attention mask |
| `precomputed_reward` | float | 预计算的标量奖励 |
| `response_rewards` | list[float] | G 个 rollout 的奖励（用于 V* 估计） |
| `data_source` | string | 数据来源标识（用于选择奖励函数） |

### 数据预处理

1. **处理数据集** — `scripts/data/process_datasets.sh`
2. **生成离线 responses** — `scripts/data/generate_offline_dataset.sh`
3. **评估** — `scripts/evaluation/offline_dataset_pass_at_k.sh`

---

## 奖励计算

### `compute_reward()` 函数

文件：`verl/trainer/ppo/reward.py:111-129`

```python
def compute_reward(data: DataProto, reward_fn):
    reward_result = reward_fn(data, return_dict=True)
    reward_tensor = reward_result["reward_tensor"]
    reward_extra_infos_dict = reward_result["reward_extra_info"]
    return reward_tensor, reward_extra_infos_dict
```

`reward_fn` 是一个 `RewardManager` 实例，支持多种奖励源（规则、模型、sandbox）。

### `add_precomputed_rewards()` 函数

文件：`verl/trainer/oapl/ray_trainer.py:123-133`

将预计算的标量奖励放到正确的 token 位置：

```python
def add_precomputed_rewards(batch):
    reward_tensor = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)
    for i in range(len(batch)):
        valid_response_length = attention_mask[prompt_length:].sum()
        precomputed_reward = data_item.batch["precomputed_reward"]
        reward_tensor[i, valid_response_length - 1] = precomputed_reward  # 放到最后一个有效 token
    return reward_tensor, {}
```

### 奖励管理器

`load_reward_manager()` (`reward.py:60-108`) 支持：

| 类型 | 说明 |
|------|------|
| `naive` | 默认管理器，顺序计算奖励 |
| `prime` | 并行计算奖励（多进程安全时） |
| `batch` | 批量计算奖励 |
| `dapo` | DAPO 专用管理器 |

奖励函数来源（按优先级）：
1. `custom_reward_function.path` — 用户自定义奖励函数文件
2. `reward_model.sandbox_fusion.url` — Sandbox 执行环境
3. `default_compute_score` — 内置默认奖励函数

### 异步奖励计算

```python
if self.config.reward_model.launch_reward_fn_async:
    future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
    # ... 后续通过 ray.get(future_reward) 获取结果
```

奖励计算可以异步执行，与 log-prob 计算并行，减少 wall time。

---

## 数据集类

### `RLHFDataset`

默认数据集类（`verl/utils/dataset/rl_dataset.py`），负责：
- 读取 Parquet 文件
- 应用 chat template
- Tokenize prompt
- 处理多模态数据（图片、视频）

### 自定义数据集

通过 `data.custom_cls.path` 和 `data.custom_cls.name` 指定自定义数据集类，必须继承 `torch.utils.data.Dataset`。

### 数据采样

```python
if data_config.shuffle:
    sampler = RandomSampler(dataset, generator=train_dataloader_generator)
else:
    sampler = SequentialSampler(dataset)
```

支持通过 `data.seed` 控制随机种子。
