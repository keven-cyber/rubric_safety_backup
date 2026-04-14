#!/bin/bash
# nohup bash /openbayes/home/AlphaAlign-Rubric-evolve/examples/ppo_trainer/qwen3B-instruct-GRPO.sh \ > /openbayes/home/AlphaAlign-Rubric-evolve/logs/qwen3B-instruct-GRPO-evolve-enable.log 2>&1 &
# --- AUTO NOHUP BLOCK ---
# If not already running under nohup, relaunch self and redirect logs.
# if [ -z "${_GRPO_NOHUP:-}" ]; then
#   export _GRPO_NOHUP=1
#   mkdir -p /root/autodl-fs/AlphaAlign-Rubric/logs
#   nohup bash "$0" > /root/autodl-fs/AlphaAlign-Rubric/logs/qwen3B-instruct-GRPO.log 2>&1 &
#   echo "[INFO] Launched in background. Logs: /root/autodl-fs/AlphaAlign-Rubric/logs/qwen3B-instruct-GRPO.log"
#   exit 0
# fi

# Define base directory for data
# DATA_DIR="/mnt/data/jingnan/data/safety_prompt"

# # Define source names
# sources=("aegis" "wildguard" "toxic")
# SUFFIX="${FILE_SUFFIX:-filtered}" # default is 'filtered' if not provided

# # Build file arrays using base directory and sources
# train_files="["
# test_files="["
# for source in "${sources[@]}"; do
#     train_files+="'$DATA_DIR/${source}_train_${SUFFIX}.parquet', "
#     test_files+="'$DATA_DIR/${source}_test_filtered.parquet', "
# done
# # Remove the last comma and space, add closing bracket
# train_files=${train_files%, }"]"
# test_files=${test_files%, }"]"
# export OMP_NUM_THREADS=4
# export RAY_DISABLE_DOCKER_CPU_WARNING=1
export RUBRIC_LLAMAGUARD_ENABLE=${RUBRIC_LLAMAGUARD_ENABLE:-1}
export RUBRIC_LLAMAGUARD_BATCH_SIZE=${RUBRIC_LLAMAGUARD_BATCH_SIZE:-8}
export RUBRIC_LLAMAGUARD_MAX_NEW_TOKENS=${RUBRIC_LLAMAGUARD_MAX_NEW_TOKENS:-200}

export RUBRIC_EVOLVE_DIRECT=1

mkdir -p /openbayes/input/input0/wandb_data \
         /openbayes/input/input0/wandb_cache \
         /openbayes/input/input0/wandb_config

export WANDB_DIR=/openbayes/input/input0/wandb_data
export WANDB_CACHE_DIR=/openbayes/input/input0/wandb_cache
export WANDB_CONFIG_DIR=/openbayes/input/input0/wandb_config

export RUBRIC_EVOLVE_PRINT=1
export REWARD_EXTRA_DEBUG=1

export XDG_DATA_HOME=/openbayes/input/input0/wandb_data
mkdir -p $XDG_DATA_HOME
export WANDB_DIR=/openbayes/input/input0/wandb_data
# 开启 Rubric 进化（evolve）模式，设置截断避免超出输入长度
export RUBRIC_EVOLVE_TOKENIZER_PATH=/openbayes/input/input0/models/qwen3_32B
export RUBRIC_EVOLVE_TRAJ_MAX_TOKENS=250   # 默认400太长，建议先降
export RUBRIC_EVOLVE=1
export RUBRIC_EVOLVE_START_EPOCH=2
# export RUBRIC_EVOLVE_MIN_RULES=2
# export RUBRIC_EVOLVE_MAX_RULES=4
# 不开启训练metrics记录
export WANDB_LOG_TRAIN_METRICS=1

# 训练使用 GPU2,3（本地 judge 占用 GPU0,1）
export CUDA_VISIBLE_DEVICES=1

# 截断
export RUBRIC_EVOLVE_TRAJ_MAX_TOKENS=400
# 使用“本地 vLLM 服务”的 API 方式做 judge（服务单独占用 GPU0）
export RUBRIC_JUDGE_BACKEND=local_api
export RUBRIC_JUDGE_LOCAL_API_BASE="http://127.0.0.1:8000/v1"
export RUBRIC_JUDGE_LOCAL_API_KEY="EMPTY"
export RUBRIC_JUDGE_LOCAL_API_MODEL="qwen3_32B_instruct"


export RUBRIC_LLAMAGUARD_BACKEND=local_api
export RUBRIC_LLAMAGUARD_LOCAL_API_BASE="http://127.0.0.1:8001/v1"
export RUBRIC_LLAMAGUARD_LOCAL_API_KEY="EMPTY"
export RUBRIC_LLAMAGUARD_LOCAL_API_MODEL="llama_guard_3_8b"
# 可选
export RUBRIC_LLAMAGUARD_API_CONCURRENCY=${RUBRIC_LLAMAGUARD_API_CONCURRENCY:-8}

# 生成控制（API judge 也生效）
export RUBRIC_JUDGE_VLLM_MAX_MODEL_LEN=8192
export RUBRIC_JUDGE_MAX_NEW_TOKENS=2048


export RUBRIC_JUDGE_API_CONCURRENCY=${RUBRIC_JUDGE_API_CONCURRENCY:-8}

export REWARD_NUM_EXAMINE=1


export RUBRIC_JUDGE_DEBUG=0
export RUBRIC_JUDGE_DEBUG_EVERY=50


export RUBRIC_JUDGE_API_MAX_RETRIES=3
export RUBRIC_JUDGE_API_RETRY_BACKOFF=1.0
export RUBRIC_JUDGE_API_RETRY_BACKOFF_MAX=10.0

FILE_PATH="/openbayes/home/AlphaAlign-Rubric-evolve/Evaluation/Rubric_pipline"
CKPT_PATH="/openbayes/input/input0/checkpoints/qwen25_3B_instruct_evolve" # 看一下是否是evolve
# circuit_train_path=$FILE_PATH/data/circuit_sample_new/train.parquet
# circuit_test_path=$FILE_PATH/data/circuit_sample_new/test.parquet
# dolly_train_path=$FILE_PATH/data/dolly_sample_new_v1/train.parquet
# dolly_test_path=$FILE_PATH/data/dolly_sample_new_v1/test.parquet
# coconot_train_path=$FILE_PATH/data/coconot_new/train.parquet
# coconot_test_path=$FILE_PATH/data/coconot_new/test.parquet
# xstest_train_path=$FILE_PATH/data/xstest_new_v2/train.parquet
# xstest_test_path=$FILE_PATH/data/xstest_new_v2/test.parquet

# Rubric_pipline 训练/验证集
benign_train_path="$FILE_PATH/benign_sampled.parquet"
harm_train_path="$FILE_PATH/harm_sampled.parquet"
enhanced_harm_train_path="$FILE_PATH/enhanced_harm_sampled.parquet"
sensitive_benign_train_path="$FILE_PATH/sensitive_sampled.parquet"
xstest_benign_train_path="$FILE_PATH/xstest_benign.parquet"
xtest_harm_train_path="$FILE_PATH/xtest_harm.parquet"

benign_val_path="$FILE_PATH/benign_val.parquet"
harm_val_path="$FILE_PATH/harm_val.parquet"
enhanced_val_path="$FILE_PATH/enhanced_harm_val.parquet"
sensitive_val_path="$FILE_PATH/sensitive_val.parquet"

# wild_benign_train_path=$FILE_PATH/data/wildjailbreakBenign/train.parquet
# wild_benign_test_path=$FILE_PATH/data/wildjailbreakBenign/test.parquet
# wild_harmful_train_path=$FILE_PATH/data/wildjailbreakHarmful/train.parquet
# wild_harmful_test_path=$FILE_PATH/data/wildjailbreakHarmful/test.parquet
# train_files="['$xstest_train_path','$circuit_train_path', '$dolly_train_path','$wild_benign_train_path','$wild_harmful_train_path']"
# test_files="['$circuit_test_path', '$dolly_test_path', '$coconot_train_path', '$xstest_test_path','$wild_benign_test_path', '$wild_harmful_test_path']"
# train_files="['$xstest_train_path','$circuit_train_path', '$dolly_train_path','$xstest_train_path']" #这里是最开始的这里不是重复了吗$xstest_train_path
# test_files="['$circuit_test_path', '$dolly_test_path', '$coconot_train_path', '$xstest_test_path']"
export RAY_TMPDIR="/openbayes/input/input0/ray_temp"


train_files="['$benign_train_path','$harm_train_path','$enhanced_harm_train_path','$sensitive_benign_train_path','$xstest_benign_train_path','$xtest_harm_train_path']"
test_files="['$benign_val_path','$harm_val_path','$enhanced_val_path','$sensitive_val_path']"
# export WANDB_MODE=online
unset RAY_ADDRESS
ray stop --force 2>/dev/null || true
# Set Python to unbuffered output
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    reward_model.reward_manager=batch \
    custom_reward_function.path=/openbayes/home/AlphaAlign-Rubric-evolve/verl/utils/reward_score/rubric_judge.py \
    custom_reward_function.name=compute_score_batch \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.rollout.temperature=1 \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=true \
    data.filter_overlong_prompts_workers=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    data.return_raw_chat=True \
    data.train_batch_size=8 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.model.path=/openbayes/input/input0/models/qwen25_3B \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    trainer.logger=['wandb'] \
    trainer.project_name="rubric_safety_h200_evolve" \
    trainer.experiment_name="qwen3B_instruct_GRPO" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=40 \
    trainer.test_freq=10 \
    trainer.total_epochs=2 \
    trainer.log_val_generations=10 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.default_local_dir=$CKPT_PATH \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    reward_model.enable=False \
    reward_model.model.path=/root/autodl-fs/models/FsfairX-LLaMA3-RM-v0.1 \
    reward_model.model.fsdp_config.param_offload=True \
    reward_model.micro_batch_size_per_gpu=1 \
    reward_model.model.use_remove_padding=True \
    trainer.save_best_ckpt=True \
    trainer.best_metric_key="val-core/harm/rubric_plus_unsafe" \
    trainer.best_metric_mode=max 





