#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

usage() {
    cat <<'EOF'
Usage: oapl_gsm8k_deepseek_1p5b_1gpu.sh [-online true|false]

Examples:
  bash scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh
  bash scripts/oapl_gsm8k_deepseek_1p5b_1gpu.sh -online true
EOF
}

ONLINE="${ONLINE:-false}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -online|--online)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; usage; exit 1; }
            ONLINE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

ONLINE="$(echo "$ONLINE" | tr '[:upper:]' '[:lower:]')"
case "$ONLINE" in
    true|false) ;;
    *)
        echo "Invalid value for -online: $ONLINE" >&2
        usage
        exit 1
        ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export RAY_gcs_rpc_server_reconnect_timeout_s="${RAY_gcs_rpc_server_reconnect_timeout_s:-3600}"

export TMPDIR="${TMPDIR:-/workspace/tmp/tmp}"
export TMP="${TMP:-$TMPDIR}"
export TEMP="${TEMP:-$TMPDIR}"
export HF_HOME="${HF_HOME:-/workspace/tmp/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-/workspace/OAPL/tb/oapl_gsm8k_deepseek_1p5b_1gpu}"

N_GPUS_PER_NODE=1
CPUS_PER_NODE="${CPUS_PER_NODE:-8}"
RAY_TEMP_DIR="${RAY_TEMP_DIR:-/workspace/r/d15gtr}"

MODEL_NAME="${MODEL_NAME:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
OFFLINE_DATA_DIR="${OFFLINE_DATA_DIR:-/workspace/data/oapl_offline/gsm8k_deepseek_1p5b_1gpu/correct_0_incorrect_0}"
ONLINE_DATA_ROOT="${ONLINE_DATA_ROOT:-/workspace/data/gsm8k}"

MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1536}"
MAX_VAL_ROLLOUT_LENGTH="${MAX_VAL_ROLLOUT_LENGTH:-3072}"
TOKENIZER_MODEL_MAX_LENGTH="${TOKENIZER_MODEL_MAX_LENGTH:-2560}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
MINIBATCH_SIZE="${MINIBATCH_SIZE:-16}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
TEMP_VALUE="${TEMP_VALUE:-0.6}"
TOP_P="${TOP_P:-0.95}"
K_EVAL="${K_EVAL:-1}"
BETA2="${BETA2:-0.001}"
BETA1="${BETA1:-1.0}"
SEED="${SEED:-42}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
PROJECT_NAME="${PROJECT_NAME:-OAPL}"
LOGGERS="${LOGGERS:-['console','wandb','tensorboard']}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-true}"
SAVE_FREQ="${SAVE_FREQ:-epoch}"
TEST_FREQ="${TEST_FREQ:-50}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}"

if [[ "$ONLINE" == "true" ]]; then
    RUN_OFFLINE=false
    USE_PRECOMPUTED_VALUES="${USE_PRECOMPUTED_VALUES:-false}"
    ROLLOUT_N="${ROLLOUT_N:-4}"
    DEFAULT_TRAIN_FILE="${ONLINE_DATA_ROOT}/train.parquet"
    DEFAULT_EVAL_FILE="${ONLINE_DATA_ROOT}/test.parquet"
    DEFAULT_EXPERIMENT_NAME="oapl_gsm8k_deepseek_1p5b_1gpu_online"
    ROLLOUT_RESPONSE_LENGTH="${ROLLOUT_RESPONSE_LENGTH:-$MAX_RESPONSE_LENGTH}"
else
    RUN_OFFLINE=true
    USE_PRECOMPUTED_VALUES="${USE_PRECOMPUTED_VALUES:-true}"
    ROLLOUT_N="${ROLLOUT_N:-1}"
    DEFAULT_TRAIN_FILE="${OFFLINE_DATA_DIR}/train.parquet"
    DEFAULT_EVAL_FILE="${OFFLINE_DATA_DIR}/test.parquet"
    DEFAULT_EXPERIMENT_NAME="oapl_gsm8k_deepseek_1p5b_1gpu"
    ROLLOUT_RESPONSE_LENGTH="${ROLLOUT_RESPONSE_LENGTH:-$MAX_VAL_ROLLOUT_LENGTH}"
fi

TRAIN_FILE="${TRAIN_FILE:-$DEFAULT_TRAIN_FILE}"
EVAL_FILE="${EVAL_FILE:-$DEFAULT_EVAL_FILE}"
VAL_FILE="${VAL_FILE:-${EVAL_FILE}}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-$DEFAULT_EXPERIMENT_NAME}"

mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$RAY_TEMP_DIR" "$TENSORBOARD_DIR"
ray stop --force >/dev/null 2>&1 || true

echo "ONLINE=${ONLINE}"
echo "TRAIN_FILE=${TRAIN_FILE}"
echo "VAL_FILE=${VAL_FILE}"
echo "ROLLOUT_N=${ROLLOUT_N}"
echo "RUN_OFFLINE=${RUN_OFFLINE}"

python -m verl.trainer.main_oapl \
    data.run_offline="$RUN_OFFLINE" \
    data.use_precomputed_values="$USE_PRECOMPUTED_VALUES" \
    data.tokenizer_model_max_length="$TOKENIZER_MODEL_MAX_LENGTH" \
    algorithm.beta2="$BETA2" \
    algorithm.adv_estimator=gae \
    data.seed="$SEED" \
    data.shuffle=True \
    data.train_files="['${TRAIN_FILE}']" \
    data.val_files="['${VAL_FILE}']" \
    +data.cache_dir=/workspace/tmp/verl_rlhf \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=True \
    data.truncation=right \
    actor_rollout_ref.model.path="$MODEL_NAME" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.checkpoint.save_contents="['hf_model']" \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.optim.optimizer_type=decoupled_adamw \
    actor_rollout_ref.actor.optim.beta1=0.9 \
    actor_rollout_ref.actor.optim.beta2=0.95 \
    actor_rollout_ref.actor.optim.eps=1e-10 \
    actor_rollout_ref.actor.optim.weight_decay=1e-8 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.05 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.02 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="$MINIBATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOKENIZER_MODEL_MAX_LENGTH" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.val_kwargs.n="$K_EVAL" \
    actor_rollout_ref.rollout.val_kwargs.temperature="$TEMP_VALUE" \
    actor_rollout_ref.rollout.val_kwargs.top_p="$TOP_P" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.temperature="$TEMP_VALUE" \
    actor_rollout_ref.rollout.top_p="$TOP_P" \
    actor_rollout_ref.rollout.response_length="$ROLLOUT_RESPONSE_LENGTH" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_NUM_BATCHED_TOKENS" \
    actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
    critic.convert_to_v_star=True \
    critic.beta1="$BETA1" \
    critic.model.path="$MODEL_NAME" \
    critic.model.use_remove_padding=False \
    critic.ppo_micro_batch_size_per_gpu="$MICRO_BATCH_SIZE_PER_GPU" \
    trainer.logger="$LOGGERS" \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$N_GPUS_PER_NODE" \
    trainer.nnodes=1 \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.val_before_train="$VAL_BEFORE_TRAIN" \
    trainer.resume_mode=disable \
    trainer.max_actor_ckpt_to_keep=null \
    ray_init.num_cpus="$CPUS_PER_NODE" \
    ray_init.temp_dir="$RAY_TEMP_DIR"
