#!/bin/bash
# ============================================================
# AI-for-Science 模型评估启动脚本
# ============================================================
#
# 用法:
#   bash scripts/launch_eval.sh --checkpoint checkpoints/step-500
#   bash scripts/launch_eval.sh --checkpoint checkpoints/step-500 --task math
#   bash scripts/launch_eval.sh --checkpoint checkpoints/step-500 --task science
#   bash scripts/launch_eval.sh --checkpoint checkpoints/step-500 --task all
#
# ============================================================

set -euo pipefail

CHECKPOINT=""
TASK="all"

while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint|-c)
            CHECKPOINT="$2"
            shift 2
            ;;
        --task|-t)
            TASK="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: bash scripts/launch_eval.sh --checkpoint PATH [--task TASK]"
            echo ""
            echo "Options:"
            echo "  --checkpoint PATH   Path to model checkpoint"
            echo "  --task TASK         Evaluation task: math, science, all (default: all)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ -z "$CHECKPOINT" ]; then
    echo "Error: --checkpoint is required"
    exit 1
fi

if [ ! -d "$CHECKPOINT" ]; then
    echo "Error: Checkpoint not found: $CHECKPOINT"
    exit 1
fi

# ─── 打印配置 ───
echo "=============================================="
echo "  AI-for-Science Model Evaluation"
echo "=============================================="
echo "  Checkpoint:    $CHECKPOINT"
echo "  Task:          $TASK"
echo "=============================================="
echo ""

# ─── 运行评估 ───
case "$TASK" in
    math)
        echo ">>> Running math benchmarks..."
        python3 evaluation/math_benchmarks.py \
            --model_path "$CHECKPOINT" \
            --output_dir "eval_results/math_$(basename "$CHECKPOINT")"
        ;;
    science)
        echo ">>> Running science task evaluation..."
        python3 evaluation/science_tasks.py \
            --model_path "$CHECKPOINT" \
            --output_dir "eval_results/science_$(basename "$CHECKPOINT")"
        ;;
    all)
        echo ">>> Running math benchmarks..."
        python3 evaluation/math_benchmarks.py \
            --model_path "$CHECKPOINT" \
            --output_dir "eval_results/math_$(basename "$CHECKPOINT")"

        echo ""
        echo ">>> Running science task evaluation..."
        python3 evaluation/science_tasks.py \
            --model_path "$CHECKPOINT" \
            --output_dir "eval_results/science_$(basename "$CHECKPOINT")"
        ;;
    *)
        echo "Unknown task: $TASK"
        echo "Valid tasks: math, science, all"
        exit 1
        ;;
esac

echo ""
echo "Evaluation complete. Results saved to eval_results/"
