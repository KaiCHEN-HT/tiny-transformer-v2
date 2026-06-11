#!/bin/bash
# ============================================================
# AI-for-Science GRPO 长上下文训练启动脚本
# ============================================================
#
# 用法:
#   bash scripts/launch_train.sh                    # 默认配置
#   bash scripts/launch_train.sh --data math        # 使用数学证明数据
#   bash scripts/launch_train.sh --data physics     # 使用物理问题数据
#   MODEL=Qwen/Qwen3-14B bash scripts/launch_train.sh  # 指定模型
#
# 环境变量:
#   MODEL        - 模型路径 (默认: Qwen/Qwen3-8B-Instruct)
#   DATA_DIR     - 数据目录 (默认: $HOME/data)
#   N_GPUS       - 每个节点 GPU 数量 (默认: 8)
#   N_NODES      - 节点数 (默认: 1)
#   OUTPUT_DIR   - 输出目录 (默认: ./checkpoints)
# ============================================================

set -euo pipefail

# ─── 默认配置 ───
MODEL="${MODEL:-Qwen/Qwen3-8B-Instruct}"
DATA_DIR="${DATA_DIR:-$HOME/data}"
N_GPUS="${N_GPUS:-8}"
N_NODES="${N_NODES:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints}"
EXP_NAME="${EXP_NAME:-ai4science_grpo_$(date +%Y%m%d_%H%M)}"

# ─── 解析参数 ───
DATA_TYPE="math"

while [[ $# -gt 0 ]]; do
    case $1 in
        --data)
            DATA_TYPE="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: bash scripts/launch_train.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --data TYPE     Data type: math, physics, science_agent (default: math)"
            echo "  --model PATH    Model path or HF name (default: Qwen/Qwen3-8B-Instruct)"
            echo ""
            echo "Environment variables:"
            echo "  MODEL, DATA_DIR, N_GPUS, N_NODES, OUTPUT_DIR, EXP_NAME"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ─── 根据数据类型选择数据路径 ───
case "$DATA_TYPE" in
    math)
        TRAIN_FILES="${DATA_DIR}/math_proof/train.parquet"
        VAL_FILES="${DATA_DIR}/math_proof/test.parquet"
        REWARD_PATH="rewards/math_step_reward.py"
        ;;
    math_symbolic)
        TRAIN_FILES="${DATA_DIR}/math_proof/train.parquet"
        VAL_FILES="${DATA_DIR}/math_proof/test.parquet"
        REWARD_PATH="rewards/symbolic_verify.py"
        ;;
    physics)
        TRAIN_FILES="${DATA_DIR}/physics/train.parquet"
        VAL_FILES="${DATA_DIR}/physics/test.parquet"
        REWARD_PATH="rewards/math_step_reward.py"
        ;;
    science_agent)
        TRAIN_FILES="${DATA_DIR}/science_agent/train.parquet"
        VAL_FILES="${DATA_DIR}/science_agent/test.parquet"
        REWARD_PATH="rewards/science_judge.py"
        ;;
    *)
        echo "Unknown data type: $DATA_TYPE"
        echo "Valid types: math, math_symbolic, physics, science_agent"
        exit 1
        ;;
esac

# ─── 检查数据文件 ───
if [ ! -f "$TRAIN_FILES" ]; then
    echo "⚠️  Training data not found: $TRAIN_FILES"
    echo "Run: python3 data_preprocess/math_proof.py --local_dir ${DATA_DIR}/math_proof"
    exit 1
fi

# ─── 打印配置 ───
echo "=============================================="
echo "  AI-for-Science GRPO Training"
echo "=============================================="
echo "  Model:         $MODEL"
echo "  Data type:     $DATA_TYPE"
echo "  Train data:    $TRAIN_FILES"
echo "  Val data:      $VAL_FILES"
echo "  Reward:        $REWARD_PATH"
echo "  GPUs/node:     $N_GPUS"
echo "  Nodes:         $N_NODES"
echo "  Output:        $OUTPUT_DIR"
echo "  Experiment:    $EXP_NAME"
echo "=============================================="
echo ""

# ─── 启动训练 ───
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    --config-path=configs \
    --config-name=grpo_long_context \
    "data.train_files=${TRAIN_FILES}" \
    "data.val_files=${VAL_FILES}" \
    "actor_rollout_ref.model.path=${MODEL}" \
    "reward.custom_reward_function.path=${REWARD_PATH}" \
    "reward.custom_reward_function.name=compute_score" \
    "trainer.n_gpus_per_node=${N_GPUS}" \
    "trainer.nnodes=${N_NODES}" \
    "trainer.default_local_dir=${OUTPUT_DIR}" \
    "trainer.experiment_name=${EXP_NAME}" \
    2>&1 | tee "logs/${EXP_NAME}.log"

echo ""
echo "Training complete. Checkpoints saved to: ${OUTPUT_DIR}/${EXP_NAME}"
