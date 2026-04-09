# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OAPL (Optimal Advantage-based Policy Optimization with Lagged Inference Policy) is an off-policy RL algorithm for LLM post-training. It uses the closed-form solution to KL-regularized RL to minimize divergence between trainer and inference policies, enabling effective training with highly off-policy data. Built on the [VeRL](https://github.com/verl-project/verl) framework.

Paper: https://arxiv.org/abs/2602.19362

## Build & Install

```bash
conda create -n oapl python=3.10
conda activate oapl
USE_MEGATRON=0 USE_SGLANG=0 ./scripts/utils/install_vllm_sglang_mcore.sh
pip install -e .
```

Optional extras: `pip install -e ".[vllm]"`, `".[sglang]"`, `".[gpu]"`, `".[math]"`, `".[test]"`

## Running Tests

```bash
pip install -e ".[test]"
pytest                     # all tests
pytest path/to/test.py     # single test file
pytest path/to/test.py::test_name  # single test
```

## Use `.venv`

```
source /workspace/OAPL/.venv/bin/activate
```

## Linting

Ruff is configured in `pyproject.toml` (line-length=300). Run: `ruff check verl/`

## Training

Entry point: `python -m verl.trainer.main_oapl` with Hydra config overrides.

- Single-node: `scripts/oapl_deepcoder_offline.sh`
- Multi-node: `scripts/oapl_deepcoder_offline_multinode.sh`
- Config: `verl/trainer/config/oapl_trainer.yaml`

Key training parameters:

- `data.run_offline=True` — use pre-stored offline responses (Parquet files)
- `data.use_precomputed_values=True` — use precomputed V* values from data
- `algorithm.beta2` — KL regularization coefficient (β in the paper, default 0.001)
- `critic.beta1` — temperature for V* estimation (β₁, softmax temperature for log-sum-exp)
- `critic.convert_to_v_star=True` — convert critic values using β₁·ln(mean(exp(r/β₁)))

### Local 2-GPU Smoke Test

The following setup was validated locally for a 2-GPU smoke test with `Qwen/Qwen3-4B-Instruct-2507`.

Important notes:

- Use a single Python environment consistently. Mixing `conda` and `.venv` leads to confusing dependency resolution.
- Pin `transformers` to `<5`. Current OAPL code imports `AutoModelForVision2Seq`, which is not available in `transformers==5.x`.
- Put Ray temp files, Hugging Face cache, and VeRL dataset cache under `/workspace`, not `/tmp`, otherwise the root overlay filesystem can fill up.
- For a smoke test, it is acceptable to use `/workspace/data/oapl_round1_train.parquet` as both `train_files` and `val_files`. This is not a real held-out evaluation.

```bash
cd /workspace/OAPL

# python -m pip install --no-cache-dir "transformers[hf_xet]>=4.52,<5"
# ray stop --force

mkdir -p /workspace/tmp/tmp /workspace/tmp/hf /workspace/tmp/ray /workspace/tmp/verl_rlhf /workspace/OAPL/tb

export TRAIN_FILE="/workspace/data/oapl_round1_train.parquet"
export EVAL_FILE="/workspace/data/oapl_round1_train.parquet"
export MODEL_NAME="Qwen/Qwen3-4B-Instruct-2507"

export TMPDIR=/workspace/tmp/tmp
export TMP=/workspace/tmp/tmp
export TEMP=/workspace/tmp/tmp
export HF_HOME=/workspace/tmp/hf
export HF_DATASETS_CACHE=/workspace/tmp/hf/datasets
export TENSORBOARD_DIR=/workspace/OAPL/tb/qwen3_4b_2gpu_smoketest

CUDA_VISIBLE_DEVICES=0,1 python -m verl.trainer.main_oapl \
  data.run_offline=True \
  data.use_precomputed_values=True \
  data.train_files="['${TRAIN_FILE}']" \
  data.val_files="['${EVAL_FILE}']" \
  +data.cache_dir=/workspace/tmp/verl_rlhf \
  data.tokenizer_model_max_length=3072 \
  data.train_batch_size=8 \
  data.max_prompt_length=1024 \
  data.max_response_length=20480 \
  data.filter_overlong_prompts=True \
  data.truncation=right \
  actor_rollout_ref.model.path="${MODEL_NAME}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=2 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=3072 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
  actor_rollout_ref.rollout.response_length=4096 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  critic.convert_to_v_star=True \
  critic.beta1=1.0 \
  critic.model.path="${MODEL_NAME}" \
  critic.model.use_remove_padding=False \
  critic.ppo_micro_batch_size_per_gpu=1 \
  trainer.logger='[console,wandb,tensorboard]' \
  trainer.project_name='OAPL' \
  trainer.experiment_name='qwen3_4b_2gpu_smoketest' \
  trainer.n_gpus_per_node=2 \
  trainer.nnodes=1 \
  trainer.total_epochs=1 \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=-1 \
  trainer.resume_mode=disable \
  ray_init.num_cpus=16 \
  ray_init.temp_dir=/workspace/tmp/ray
```

## Data Pipeline

1. Process datasets: `scripts/data/process_datasets.sh`
2. Generate offline responses: `scripts/data/generate_offline_dataset.sh`
3. Evaluate: `scripts/evaluation/offline_dataset_pass_at_k.sh`

Data format: Parquet files with prompts, offline responses, precomputed rewards, and optionally precomputed value estimates.

## Architecture

### Core Algorithm (`verl/trainer/oapl/`)

The OAPL loss function (Eq. 3 in the paper) is a squared regression:

```
loss = (β · ln(π(y|x)/π_vllm(y|x)) - A*(x,y))²
```

where A*(x,y) = r(x,y) - V*(x) is the optimal advantage.

- **`core_algos.py`** — `compute_policy_loss()`: computes the squared residual loss. Takes `response_mask`, `ref_log_prob` (π_vllm), `log_prob` (π), `values` (V*), `token_level_rewards`, and `beta2` (β). The residual is `β·log_ratio - advantage`, loss is `residuals²`.
- **`ray_trainer.py`** — `RayOAPLTrainer`: extends `RayPPOTrainer`, orchestrates the offline training loop. Handles offline response loading, reward computation, V* estimation, reference log-prob computation, and actor updates via Ray.

### Workers (`verl/workers/`)

- **`actor/dp_actor_oapl.py`** — `DataParallelOAPLActor`: extends PPO actor with OAPL-specific `update_policy()`. Computes forward/reverse KL, importance sampling ratios, and detailed residual metrics.
- **`fsdp_workers_oapl.py`** — `ActorRolloutRefWorker`: OAPL-specific FSDP worker that initializes `DataParallelOAPLActor` instead of the PPO actor.

### Distributed Training

- **Single Controller pattern**: Ray-based coordinator (`verl/single_controller/`) manages remote worker groups.
- **Worker roles**: Actor (policy training), Rollout (generation via vLLM/SGLang), Reference (ref policy log-probs), Critic (value estimation), Reward Model.
- **Parallelism**: FSDP (default) or Megatron-LM for model sharding; data parallelism across workers.
- **Configuration**: Hydra framework with YAML configs in `verl/trainer/config/`.

### Data Protocol (`verl/protocol.py`)

`DataProto` is the base data transfer object used for inter-module communication. Supports tensor batches, non-tensor batches, and metadata. Used throughout the training pipeline.

### Key Differences from PPO/GRPO

- No importance sampling ratios or clipping — uses squared regression loss directly
- No on-policy rollout requirement — trains on pre-collected offline data
- V* estimated from groups of rollouts via log-sum-exp (Eq. 2): `V*(x) = β·ln(mean(exp(r(x,y)/β)))`
- Policy lag can be 400+ gradient steps (vs ~1 for standard approaches)
- KL regularization is to π_vllm (inference policy), NOT to a frozen reference policy

### Model Support

Models registered in `verl/models/registry.py`: Qwen2, Llama, Mistral, and other HuggingFace `AutoModelForCausalLM` compatible models. Default model: `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`.

### Every time the task finished, please say 喵~
