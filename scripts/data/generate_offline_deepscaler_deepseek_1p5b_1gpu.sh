#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export LOGLEVEL="${LOGLEVEL:-INFO}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-86400}"
export RAY_gcs_rpc_server_reconnect_timeout_s="${RAY_gcs_rpc_server_reconnect_timeout_s:-3600}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export TMPDIR="${TMPDIR:-/workspace/tmp/tmp}"
export TMP="${TMP:-$TMPDIR}"
export TEMP="${TEMP:-$TMPDIR}"
export HF_HOME="${HF_HOME:-/workspace/tmp/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

N_GPUS_PER_NODE=1
N_CPUS_PER_NODE="${N_CPUS_PER_NODE:-8}"
RAY_TEMP_DIR="${RAY_TEMP_DIR:-/workspace/r/d15dgen}"
MODEL_NAME="${MODEL_NAME:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
DATASET_ROOT="${DATASET_ROOT:-/workspace/data/deepscaler_math}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/data/oapl_offline/deepscaler_deepseek_1p5b_1gpu}"
TEMP_VALUE="${TEMP_VALUE:-0.6}"
TOP_P="${TOP_P:-0.95}"
NUM_RESPONSES="${NUM_RESPONSES:-4}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1536}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
SEED="${SEED:-42}"
FILTER_THRESHOLDS="${FILTER_THRESHOLDS:-0,1,2,4}"
ABILITY="math"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
LOG_PROB_MB_PER_GPU="${LOG_PROB_MB_PER_GPU:-8}"
INCLUDE_CHAT_TEMPLATE="${INCLUDE_CHAT_TEMPLATE:-true}"

mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$RAY_TEMP_DIR" "$OUTPUT_DIR"

run_split() {
    local split="$1"
    local dataset_path="${DATASET_ROOT}/${split}.parquet"
    echo "Generating offline dataset for split=${split}"
    echo "Model: ${MODEL_NAME}"
    echo "Dataset: ${dataset_path}"
    echo "Output: ${OUTPUT_DIR}"

    ray stop --force >/dev/null 2>&1 || true

    python -m verl.trainer.generate_offline_dataset \
        model.path="$MODEL_NAME" \
        data.dataset_path="$dataset_path" \
        data.ability="$ABILITY" \
        data.num_responses="$NUM_RESPONSES" \
        data.batch_size="$BATCH_SIZE" \
        data.output_dir="$OUTPUT_DIR" \
        data.include_chat_template="$INCLUDE_CHAT_TEMPLATE" \
        data.filter_all_correct=true \
        data.filter_all_incorrect=true \
        "data.filter_correct_thresholds=\"${FILTER_THRESHOLDS}\"" \
        "data.filter_incorrect_thresholds=\"${FILTER_THRESHOLDS}\"" \
        trainer.nnodes=1 \
        trainer.n_gpus_per_node="$N_GPUS_PER_NODE" \
        rollout.temperature="$TEMP_VALUE" \
        rollout.top_p="$TOP_P" \
        rollout.prompt_length="$MAX_PROMPT_LENGTH" \
        rollout.response_length="$MAX_RESPONSE_LENGTH" \
        rollout.tensor_model_parallel_size=1 \
        rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
        rollout.max_num_batched_tokens="$MAX_NUM_BATCHED_TOKENS" \
        rollout.log_prob_micro_batch_size_per_gpu="$LOG_PROB_MB_PER_GPU" \
        actor.ulysses_sequence_parallel_size=1 \
        rollout.enforce_eager=true \
        rollout.free_cache_engine=true \
        ray_init.num_cpus="$N_CPUS_PER_NODE" \
        ray_init.temp_dir="$RAY_TEMP_DIR" \
        rollout.seed="$SEED"
}

run_split train
run_split test

ray stop --force >/dev/null 2>&1 || true
echo "Offline dataset generation complete: ${OUTPUT_DIR}"
