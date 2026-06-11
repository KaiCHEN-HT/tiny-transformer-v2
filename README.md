# tiny-transformer-v2

基于火山引擎 [verl](https://github.com/volcengine/verl) 框架的 **AI-for-Science 模型后训练**项目，使用 GRPO (Group Relative Policy Optimization) 算法进行强化学习微调。

## 核心能力

- **长程推理** (Long-range reasoning) — 支持 32k+ tokens 上下文
- **数学公式推导与符号计算** — 集成 sympy 进行精确符号验证
- **科学智能体** (Science Agent) — 多轮工具调用，支持自主科学推理

## 快速开始

### 环境安装

```bash
# 将 tiny-transformer-v2 放到 verl 仓库同级目录
cd verl && pip install -e .
cd ../tiny-transformer-v2 && pip install -e .

# 安装训练依赖
pip install -e ".[train]"

# 安装全部依赖 (含开发工具)
pip install -e ".[all]"
```

### 数据准备

```bash
python data_preprocess/math_proof.py --local_dir ~/data/math_proof
python data_preprocess/physics_problems.py --local_dir ~/data/physics
python data_preprocess/science_agent_data.py --local_dir ~/data/science_agent
```

### 启动训练

```bash
# 使用默认配置 (数学证明数据集)
bash scripts/launch_train.sh

# 指定数据类型
bash scripts/launch_train.sh --data physics
bash scripts/launch_train.sh --data science_agent

# 自定义模型和 GPU
MODEL=Qwen/Qwen3-14B N_GPUS=4 bash scripts/launch_train.sh --data math
```

训练配置覆盖 (Hydra CLI):

```bash
python -m verl.trainer.main_ppo \
  --config-path=configs \
  --config-name=grpo_long_context \
  data.train_files=$HOME/data/math_proof/train.parquet \
  actor_rollout_ref.model.path=Qwen/Qwen3-8B-Instruct \
  trainer.total_epochs=15
```

### 评估模型

```bash
bash scripts/launch_eval.sh --checkpoint checkpoints/step-500 --task all
```

## 项目架构

```
tiny-transformer-v2/
├── configs/                  # Hydra 训练配置 (YAML)
│   ├── base.yaml             # 基础配置模板
│   ├── grpo_long_context.yaml # GRPO 长上下文训练配置
│   └── tool_config.yaml      # 有状态工具定义
├── data_preprocess/          # 数据集预处理 → Parquet
│   ├── math_proof.py         #   数学证明
│   ├── physics_problems.py   #   物理/化学问题
│   ├── science_agent_data.py #   科学智能体多轮数据
│   └── utils.py              #   公共工具
├── rewards/                  # 自定义奖励函数 (verl 插件)
│   ├── math_step_reward.py   #   逐步数学推理评分
│   ├── symbolic_verify.py    #   Sympy 符号等价性验证
│   └── science_judge.py      #   LLM-as-Judge 科学评估
├── tools/                    # 科学计算工具 (@function_tool)
│   ├── sympy_calc.py         #   符号计算 (5 个工具)
│   ├── unit_converter.py     #   科学单位转换 (80+ 单位)
│   ├── formula_verifier.py   #   公式等价性验证
│   └── sympy_utils.py        #   Sympy 解析公共工具
├── scripts/                  # 启动脚本
│   ├── launch_train.sh       #   训练启动
│   └── launch_eval.sh        #   评估启动
├── evaluation/               # 评估基准
│   ├── math_benchmarks.py    #   MATH-500 / GSM8K
│   └── science_tasks.py      #   物理/化学/符号计算评估
├── tests/                    # 单元测试
├── pyproject.toml
└── CLAUDE.md                 # AI 助手指令
```

## 核心技术栈

| 组件 | 技术 |
|------|------|
| 训练框架 | verl (volcengine/verl) + Ray |
| 算法 | GRPO (critic-less) |
| 推理引擎 | vLLM (推荐) / SGLang |
| 配置管理 | Hydra (YAML 继承) |
| 符号计算 | sympy |
| 数据格式 | Parquet (verl 标准 RL 格式) |

## 关键特性

### 长序列去偏

几何均值拒绝采样 (`seq_mean_k1`) 避免长序列被不公平拒绝，token 级重要性采样降低方差。

### 多轮工具调用

模型可在推理时自主调用 sympy 等科学工具，max 10 轮交互，支持跨 turn 状态传递。

### Partial Credit 评分

即使最终答案错误，正确的推理过程仍可获得最高 0.4 分，鼓励模型保持推理质量。

## 自定义奖励函数

奖励函数签名: `compute_score(data_source, solution_str, ground_truth, extra_info) -> dict`

```python
# rewards/my_reward.py
def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    ...
    return {"score": 0.85, "acc": True}
```

通过 Hydra 配置启用:

```bash
reward.custom_reward_function.path=rewards/my_reward.py
reward.custom_reward_function.name=compute_score
```

## 自定义科学工具

```python
from verl.tools.function_tool import function_tool

@function_tool
def my_tool(param: str) -> dict:
    """工具说明 (自动生成 JSON schema)。"""
    ...
```

## 数据格式

verl RL 训练数据为 Parquet 格式，必需字段:

| 字段 | 类型 | 说明 |
|------|------|------|
| `data_source` | str | 数据集标识，用于匹配奖励函数 |
| `prompt` | str | Chat template 格式的 prompt |
| `ability` | str | 任务类别 (如 "math_reasoning") |
| `reward_model.ground_truth` | str | 正确答案 |
| `extra_info` | dict | 额外元数据 (可选) |

## 运行测试

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## License

MIT License — 详见 [LICENSE](LICENSE)
