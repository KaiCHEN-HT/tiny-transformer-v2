# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

基于火山引擎 [verl](https://github.com/volcengine/verl) 框架的 AI-for-Science 模型后训练项目，专注于:
- 长程推理 (long-range reasoning，32k+ tokens)
- 数学公式推导与符号计算
- 科学智能体 (science agent) 多轮工具调用

## 技术栈

- **训练框架**: verl (volcengine/verl)，基于 Ray + Hydra 配置的混合流 RL 训练
- **算法**: GRPO (Group Relative Policy Optimization, critic-less)
- **推理引擎**: vLLM (推荐) 或 SGLang (高级特性)
- **工具**: sympy (符号计算), unit-converter
- **数据格式**: Parquet (verl 标准 RL 数据格式)

## 项目架构

```
tiny-transformer-v2/
├── configs/                  # Hydra 训练配置 (YAML)
│   ├── base.yaml             # 基础配置
│   ├── grpo_long_context.yaml # GRPO 长上下文训练配置
│   └── tool_config.yaml      # 科学工具定义
├── data_preprocess/          # 数据集预处理脚本 -> Parquet
├── rewards/                  # 自定义奖励函数 (verl 插件)
├── tools/                    # 科学计算工具 (verl function_tool)
├── scripts/                  # 训练/评估启动脚本
├── evaluation/               # 评估基准
└── pyproject.toml
```

## 常用命令

### 环境安装

```bash
# 将 tiny-transformer-v2 目录放到 verl 仓库同级，然后软链或直接集成
cd verl && pip install -e .
cd ../tiny-transformer-v2 && pip install -e .
```

### 数据准备

```bash
python3 data_preprocess/math_proof.py --local_dir ~/data/math_proof
python3 data_preprocess/physics_problems.py --local_dir ~/data/physics
python3 data_preprocess/science_agent_data.py --local_dir ~/data/science_agent
```

### 训练

```bash
bash scripts/launch_train.sh
```

核心配置覆盖通过 Hydra CLI:

```bash
python3 -m verl.trainer.main_ppo \
  --config-path=configs \
  --config-name=grpo_long_context \
  data.train_files=$HOME/data/math_proof/train.parquet \
  actor_rollout_ref.model.path=Qwen/Qwen3-8B-Instruct \
  trainer.total_epochs=15
```

### 评估

```bash
python3 evaluation/math_benchmarks.py --model_path ./checkpoints/step-100
python3 evaluation/science_tasks.py --model_path ./checkpoints/step-100
```

## 关键 verl 扩展模式

### 自定义奖励函数

奖励函数签名: `compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info: dict) -> dict`

通过 Hydra 配置指定:
```bash
reward.custom_reward_function.path=rewards/math_step_reward.py
reward.custom_reward_function.name=compute_score
```

### 科学计算工具

使用 verl 的 `@function_tool` 装饰器 (无状态):
```python
from verl.tools.function_tool import function_tool

@function_tool
def my_tool(param: str) -> dict:
    """工具说明 (自动生成 JSON schema)。"""
    ...
```

通过配置启用:
```bash
actor_rollout_ref.rollout.multi_turn.enable=True
actor_rollout_ref.rollout.multi_turn.function_tool_path=tools/sympy_calc.py
```

### 长上下文关键参数

| 参数 | 作用 |
|---|---|
| `actor_rollout_ref.actor.ulysses_sequence_parallel_size` | 序列并行度 |
| `actor_rollout_ref.actor.use_dynamic_bsz=True` | 动态批次 |
| `data.max_response_length` | 最大生成长度 |
| `algorithm.rollout_rs=seq_mean_k1` | 几何均值拒绝采样避免长序列惩罚 |

## 数据格式要求

verl RL 训练数据必须是 Parquet 格式，包含以下字段:
- `data_source`: 数据集名称 (用于匹配奖励函数)
- `prompt`: HuggingFace chat template 格式的 prompt
- `ability`: 任务类别 (如 "math_reasoning")
- `reward_model.ground_truth`: 正确答案
- `extra_info`: 额外元数据 (可选)
