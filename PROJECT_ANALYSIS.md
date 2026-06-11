# tiny-transformer-v2 项目深度分析报告

> 分析日期: 2026-06-11 | 版本: 0.1.0 | 作者: KaiCHEN-HT (MIT License)

---

## 一、项目概要

**tiny-transformer-v2** 是基于火山引擎 [verl](https://github.com/volcengine/verl) 框架的 **AI-for-Science 模型后训练项目**，使用 GRPO (Group Relative Policy Optimization) 算法对语言模型进行强化学习微调，专注于三个核心能力:

1. **长程推理** (Long-range reasoning, 32k+ tokens)
2. **数学公式推导与符号计算**
3. **科学智能体多轮工具调用** (Science Agent)

项目采用 Ray + Hydra 分布式训练架构，推理引擎支持 vLLM/SGLang，工具链集成 sympy 符号计算与单位转换。

---

## 二、项目结构分析

```
tiny-transformer-v2/
├── configs/                        # Hydra YAML 配置 (3 文件)
│   ├── base.yaml                   #   基础配置 (39 行)
│   ├── grpo_long_context.yaml      #   GRPO 长上下文训练配置 (149 行)
│   └── tool_config.yaml            #   有状态工具配置 (25 行)
├── data_preprocess/                # 数据预处理 (3 文件, 3 个数据集类型)
│   ├── math_proof.py               #   数学证明数据集 (201 行)
│   ├── physics_problems.py         #   物理/化学问题数据集 (217 行)
│   └── science_agent_data.py       #   科学智能体多轮交互数据 (231 行)
├── rewards/                        # 自定义奖励函数 (4 文件)
│   ├── __init__.py                 #   包入口 + 导出
│   ├── math_step_reward.py         #   逐步数学推理验证 (200 行)
│   ├── science_judge.py            #   LLM-as-Judge 科学评估 (237 行)
│   └── symbolic_verify.py          #   Sympy 符号等价性验证 (229 行)
├── tools/                          # 科学计算工具 (4 文件)
│   ├── __init__.py                 #   包入口 + 导出
│   ├── sympy_calc.py               #   Sympy 符号计算 (312 行)
│   ├── formula_verifier.py         #   公式等价性验证 (205 行)
│   └── unit_converter.py           #   科学单位转换 (267 行)
├── scripts/                        # 启动脚本 (2 文件)
│   ├── launch_train.sh             #   训练启动 (130 行)
│   └── launch_eval.sh              #   评估启动 (98 行)
├── evaluation/                     # 评估基准 (2 文件)
│   ├── math_benchmarks.py          #   数学基准: MATH-500/GSM8K (244 行)
│   └── science_tasks.py            #   科学任务: 物理/化学/符号计算 (365 行)
├── .spec-workflow/                 # Spec-workflow 模板 (空 specs/steering)
│   ├── templates/                  #   6 个标准模板
│   └── user-templates/             #   用户自定义模板目录
├── pyproject.toml                  # Python 项目配置
├── CLAUDE.md                       # AI 助手指令
├── .gitignore                      # 标准 Python gitignore
├── LICENSE                         # MIT License
└── README.md                       # 仅标题 (待补充)
```

**统计**: 19 个源文件, 约 3,100 行代码 (含配置/脚本), 零依赖的纯 Python 包结构。

---

## 三、核心组件深度分析

### 3.1 配置系统 (`configs/`)

#### base.yaml — 基础配置层
```yaml
核心参数:
  - tokenizer.trust_remote_code: True
  - data.filter_overlong_prompts: True, truncation: error
  - algorithm.adv_estimator: grpo, gamma: 1.0, lam: 0.95
  - KL 控制: fixed kl_coef=0.001, target_kl=0.1
  - GRPO 特有: norm_adv_by_std_in_grpo=True (组内优势归一化)
  - trainer: console+wandb, save_freq=100, test_freq=50, total_epochs=10
```

#### grpo_long_context.yaml — 核心训练配置 (149 行)
```
关键设计决策:
┌──────────────────────────────────────────────────────────────┐
│ 数据层                                                        │
│   max_prompt_length: 4096, max_response_length: 16384         │
│   → 总上下文窗口 ~20K tokens                                   │
├──────────────────────────────────────────────────────────────┤
│ Actor 层 (FSDP 策略)                                          │
│   ulysses_sequence_parallel_size: 4 (序列并行)                │
│   use_dynamic_bsz: True (动态批次大小)                        │
│   ppo_max_token_len_per_gpu: 32768                            │
│   ppo_micro_batch_size_per_gpu: 2                             │
│   use_kl_loss: True (组内 KL 损失, 替代 in-reward KL)         │
│   entropy_coeff: 0.01 (鼓励探索)                              │
├──────────────────────────────────────────────────────────────┤
│ Rollout 层 (vLLM 推理)                                        │
│   n: 8 (每个 prompt 采样 8 个 response → GRPO 组大小=8)      │
│   temperature: 0.7, top_p: 0.9, top_k: 50                     │
│   enable_chunked_prefill: True (长序列优化)                   │
│   enable_prefix_caching: True                                 │
│   多轮工具调用: max 10 turns, function_tool_path 指向 sympy   │
├──────────────────────────────────────────────────────────────┤
│ 长序列去偏 (Rollout Correction)                                │
│   rollout_is: token (token 级重要性采样, 低方差)               │
│   rollout_is_threshold: 2.0 (权重裁剪)                        │
│   rollout_rs: seq_mean_k1 (几何均值拒绝采样)                  │
│   rollout_rs_threshold: 1.5                                   │
│   bypass_mode: False → 三策略精确校正模式                      │
├──────────────────────────────────────────────────────────────┤
│ Critic: null (GRPO 无评论家)                                  │
└──────────────────────────────────────────────────────────────┘
```

#### tool_config.yaml — 有状态工具配置
- 定义了 `StatefulSympyTool` (带 session 缓存的有状态版本)
- 预留 Wolfram Alpha、科学常量数据库等外部工具接口

### 3.2 数据预处理 (`data_preprocess/`)

三种数据集类型，均输出 **verl 标准 Parquet 格式** (schema: data_source, prompt, ability, reward_model, extra_info):

| 脚本 | 数据集类型 | data_source | ability | 内置示例数 |
|------|-----------|-------------|---------|-----------|
| `math_proof.py` | 数学证明 | `math_proof` / `math_proof_symbolic` | `math_reasoning` | 8 题 |
| `physics_problems.py` | 物理/化学 | `physics_{topic}` / `chemistry_general` | `physics_reasoning` | 8 题 |
| `science_agent_data.py` | 多轮工具调用 | `science_agent_{domain}` | `science_agent` | 4 题 |

**共同特征**:
- 支持 JSONL 和 HuggingFace datasets 两种输入格式
- 无输入时自动生成示例数据 (便于快速验证)
- 使用 `<|im_start|>user/assistant/tool<|im_end|>` chat template
- 90/10 train/test 分割

**`science_agent_data.py` 的独特性**: 处理多轮工具调用轨迹，将 `messages` 列表中的 tool_calls 序列化为 `<tool_call>` 标签嵌入 prompt，支持跨 turn 上下文传递。

### 3.3 奖励函数 (`rewards/`)

verl 奖励函数标准签名: `compute_score(data_source, solution_str, ground_truth, extra_info) -> dict`

#### math_step_reward.py — 逐步推理评分
```
评分公式:
  base_score = 0.15 * format_score + 0.25 * reasoning_quality
  answer_bonus = 0.6 (if correct)
  total_score = base_score + answer_bonus

推理步骤提取策略 (优先级递减):
  1. 编号模式: "1.", "Step 1:", "步骤 1:"
  2. 段落模式: 空行分割
  3. 句子模式: 按标点分割 (>20 字符)

步骤连贯性验证:
  - 缺少数学符号 → 0.5
  - 步骤过短 → 0.6
  - 缺少推理连接词 → 0.7
  - 通过 → 1.0

答案匹配: 字符串精确匹配 + 数值容差(1e-4 绝对 / 1% 相对)
```

**设计亮点**: 即使最终答案错误，仍对正确的推理过程给予 partial credit (最高 0.4 分)，鼓励模型保持推理质量。

#### symbolic_verify.py — 符号计算验证
```
验证类型自动检测:
  - "integrate" / "∫" / "积分"         → 积分验证 (求导还原)
  - "ode" / "pde" / "微分方程"          → 微分方程验证
  - "matrix" / "eigenvalue" / "矩阵"    → 矩阵验证
  - 默认                                 → 代数等式验证 (差简化为 0)

安全机制:
  - multiprocessing.Process + 10s timeout
  - 子进程隔离 sympy 崩溃
  - fallback: 纯文本匹配
```

#### science_judge.py — LLM-as-Judge
```
评估维度:
  1. Logical Coherence (逻辑连贯性): 0-1
  2. Formula Correctness (公式正确性): 0-1
  3. Conclusion Validity (结论有效性): 0-1

双模式运行:
  - 异步模式: httpx → OpenAI-compatible API (gpt-4o-mini)
  - 同步 fallback: 启发式评分 (长度/公式数量/答案子串匹配)

容错设计:
  - API 不可用时自动降级为启发式评分
  - JSON 解析失败返回默认 0.5 分
```

### 3.4 科学计算工具 (`tools/`)

所有工具使用 verl 的 `@function_tool` 装饰器，自动生成 OpenAI tool schema。

#### sympy_calc.py — 符号计算 (312 行, 5 个工具)

| 工具 | 功能 | 关键参数 |
|------|------|---------|
| `sympy_simplify` | 代数简化 | expression, assume_positive |
| `sympy_solve` | 方程求解 | equation, variable, domain (real/complex) |
| `sympy_integrate` | 积分计算 | expression, variable, lower/upper_bound |
| `sympy_differentiate` | 求导 | expression, variable, order |
| `sympy_limit` | 极限 | expression, variable, point, direction |

**设计模式**: 每个工具都有 verl 未安装时的 fallback 装饰器，支持独立测试。

#### unit_converter.py — 单位转换 (267 行)

支持 **8 大类别**、**80+ 单位**:
- length (长度): m, km, cm, nm, angstrom, in, ft, mi, au, ly, pc...
- mass (质量): kg, g, mg, ton, lb, oz, amu, solar_mass...
- time (时间): s, min, h, day, year, ms, us, ns...
- energy (能量): J, kJ, eV, MeV, GeV, cal, kcal, Wh, erg, hartree...
- pressure (压力): Pa, kPa, bar, atm, mmHg, torr, psi...
- temperature (温度): K, C, F (特殊转换公式)
- force (力): N, kN, dyne, lbf
- power (功率): W, kW, MW, GW, hp

**温度特殊处理**: 使用线性变换公式而非乘法系数。

#### formula_verifier.py — 公式验证 (205 行)

四层验证策略 (优先级递减):
1. **符号差简化** (`expr1 - expr2 == 0`)
2. **比值简化** (`expr1 / expr2 == 1`)
3. **数值采样** (8 个测试点的相对误差 < 1e-10)
4. **纯数值比较** (无自由变量时)

### 3.5 评估系统 (`evaluation/`)

#### math_benchmarks.py — 数学基准 (244 行)
- 支持 MATH-500 (HuggingFaceH4/MATH-500) 和 GSM8K (openai/gsm8k)
- 答案提取: `\boxed{}` (MATH) / `####` (GSM8K)
- 推理配置: temperature=0.0, max_new_tokens=8192, greedy decode
- 每 10 题输出进度和当前准确率

#### science_tasks.py — 科学任务评估 (365 行)
- 内置 4 个领域的评估问题集:
  - **physics**: 5 题 (力学/热力学/电磁学/量子)
  - **chemistry**: 3 题 (配平/pH/平衡常数)
  - **symbolic_math**: 4 题 (微积分/线性代数)
  - **science_agent**: 2 题 (理想气体/逃逸速度)
- 答案比较: 字符串匹配 + 1% 数值容差
- 输出: per_domain 和 overall 准确率, JSON 详细结果

### 3.6 启动脚本 (`scripts/`)

#### launch_train.sh (130 行)
```
环境变量控制: MODEL, DATA_DIR, N_GPUS, N_NODES, OUTPUT_DIR, EXP_NAME
数据类型映射:
  math           → math_step_reward.py
  math_symbolic  → symbolic_verify.py
  physics        → math_step_reward.py
  science_agent  → science_judge.py

核心命令:
  python3 -m verl.trainer.main_ppo \
    --config-path=configs \
    --config-name=grpo_long_context \
    data.train_files=... reward.custom_reward_function.path=... \
    2>&1 | tee logs/${EXP_NAME}.log
```

#### launch_eval.sh (98 行)
```
支持 task: math, science, all
输出: eval_results/{math,science}_{checkpoint_name}/
```

---

## 四、技术架构图

```
┌─────────────────────────────────────────────────────────────┐
│                      tiny-transformer-v2                     │
│                   AI-for-Science 后训练框架                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐                │
│  │ 数学证明  │   │ 物理/化学 │   │ 科学智能体 │  数据预处理    │
│  │ math_proof│   │ physics  │   │science_agt│                │
│  └─────┬─────┘   └─────┬─────┘   └─────┬─────┘                │
│        │               │               │                     │
│        └───────────────┼───────────────┘                     │
│                        ▼                                     │
│              ┌─────────────────┐                             │
│              │  Parquet 数据集  │   verl 标准格式              │
│              └────────┬────────┘                             │
│                       ▼                                      │
│  ┌──────────────────────────────────────────────┐            │
│  │           GRPO 训练引擎 (verl)                │            │
│  │                                              │            │
│  │  ┌──────────┐  ┌──────────┐  ┌───────────┐  │            │
│  │  │  Actor   │  │   Ref    │  │  Rollout  │  │            │
│  │  │  (FSDP)  │  │  (FSDP)  │  │  (vLLM)   │  │            │
│  │  └────┬─────┘  └────┬─────┘  └─────┬─────┘  │            │
│  │       │             │              │        │            │
│  │       │     ┌───────┘              │        │            │
│  │       │     │  KL 散度约束         │        │            │
│  │       ▼     ▼                      ▼        │            │
│  │  ┌─────────────────────────────────────┐    │            │
│  │  │        GRPO 组内优势估计             │    │            │
│  │  │  n=8 采样 → 组内归一化 → 拒绝采样    │    │            │
│  │  └─────────────────────────────────────┘    │            │
│  └──────────────────────────────────────────────┘            │
│                       │                                      │
│                       ▼                                      │
│  ┌──────────────────────────────────────────────┐            │
│  │           奖励计算 (Reward)                    │            │
│  │                                              │            │
│  │  ┌─────────────────┐  ┌───────────────────┐  │            │
│  │  │ math_step_reward│  │  symbolic_verify  │  │            │
│  │  │ (逐步推理评分)   │  │  (sympy 符号验证)  │  │            │
│  │  └─────────────────┘  └───────────────────┘  │            │
│  │  ┌─────────────────────────────────────────┐ │            │
│  │  │         science_judge                    │ │            │
│  │  │  (LLM-as-Judge → 启发式 fallback)       │ │            │
│  │  └─────────────────────────────────────────┘ │            │
│  └──────────────────────────────────────────────┘            │
│                       │                                      │
│                       ▼                                      │
│  ┌──────────────────────────────────────────────┐            │
│  │          科学工具 (Multi-turn Tool)            │            │
│  │                                              │            │
│  │  ┌──────────┐ ┌──────────┐ ┌─────────────┐  │            │
│  │  │sympy_calc│ │unit_conv │ │formula_verify│  │            │
│  │  │ 5 工具   │ │80+ 单位  │ │ 2 工具       │  │            │
│  │  └──────────┘ └──────────┘ └─────────────┘  │            │
│  └──────────────────────────────────────────────┘            │
│                       │                                      │
│                       ▼                                      │
│  ┌──────────────────────────────────────────────┐            │
│  │           评估 (Evaluation)                    │            │
│  │  math_benchmarks.py  │  science_tasks.py      │            │
│  │  MATH-500 / GSM8K    │  物理/化学/符号/智能体  │            │
│  └──────────────────────────────────────────────┘            │
└──────────────────────────────────────────────────────────────┘
```

---

## 五、代码质量评估

### 5.1 设计模式与架构

| 维度 | 评价 | 说明 |
|------|------|------|
| **模块化** | ★★★★☆ | 6 个独立包, 职责清晰 (configs/data/rewards/tools/eval/scripts) |
| **接口一致性** | ★★★★★ | 所有奖励函数遵循统一的 `compute_score` 签名 |
| **可扩展性** | ★★★★☆ | Hydra 配置继承 + plugin 式奖励/工具注册 |
| **错误处理** | ★★★★☆ | sympy 子进程超时隔离; LLM judge fallback 链 |
| **测试覆盖** | ★☆☆☆☆ | **无任何单元测试** |
| **文档** | ★★★☆☆ | 代码注释详尽, 但 README 空白, 无 API 文档 |

### 5.2 SOLID 原则遵循

- **S (单一职责)**: ✅ 每个文件高度聚焦单一任务
- **O (开闭原则)**: ✅ 通过 Hydra 配置扩展, 无需修改核心代码
- **L (里氏替换)**: ✅ 奖励函数/工具接口可互换
- **I (接口隔离)**: ✅ `function_tool` 自动生成最小化 schema
- **D (依赖倒置)**: ⚠️ 工具对 verl 的直接 import 依赖, 但有 fallback

### 5.3 DRY 违规发现

1. **JSONL 加载重复**: `math_proof.py:70-76`, `physics_problems.py:142-148`, `science_agent_data.py:163-169` 中 JSONL 加载逻辑完全相同
2. **sympy parse 重复**: `sympy_calc.py`, `formula_verifier.py` 中 sympy parser 初始化代码重复 7 次
3. **normalize_answer 重复**: `math_benchmarks.py:68-70` 和 `symbolic_verify.py` 末尾有类似的答案标准化逻辑

### 5.4 安全与鲁棒性

| 机制 | 位置 | 说明 |
|------|------|------|
| 子进程隔离 | `symbolic_verify.py:186-191` | sympy 在独立进程中运行, 10s 超时 |
| API 降级 | `science_judge.py:219-228` | LLM judge 失败自动 fallback 启发式 |
| 工具 fallback | `sympy_calc.py:18-24` | verl 未安装时的 `function_tool` 空装饰器 |
| 数据校验 | 所有预处理脚本 | 文件存在性检查 + 格式验证 |

---

## 六、关键技术决策分析

### 决策 1: 选择 GRPO 而非 PPO
- **优势**: 无需训练独立的 critic 网络, 节省 50% GPU 内存
- **代价**: 每个 prompt 需采样多个 response (n=8), 推理成本 ×8
- **适用场景**: 本项目推理成本可控 (科学问题推理量有限), 且组内归一化天然适合数学/科学评测

### 决策 2: 三策略 Rollout Correction
- `rollout_is: token` — token 级重要性采样, 比 sequence 级方差更低
- `rollout_rs: seq_mean_k1` — 几何均值拒绝采样, 避免长序列被不公平惩罚
- `bypass_mode: False` — 精确校正而非近似, 适合需要精确奖励的科学任务

### 决策 3: KL 损失内置在 Actor 中
- 配置 `use_kl_loss: True, kl_loss_type: low_var_kl`
- 替代传统的 in-reward KL penalty
- 优势: 梯度直接来自 KL 损失, 训练更稳定

### 决策 4: FSDP + Ulysses 序列并行
- `ulysses_sequence_parallel_size: 4` — 将长序列切分到 4 个 GPU
- `use_remove_padding: True` — 去掉 padding token 节省计算
- 适用 32k+ token 的长上下文训练

---

## 七、依赖链分析

```
外部依赖 (pyproject.toml 未声明, 从代码 import 推断):

核心框架:
  - verl (volcengine/verl)          — RL 训练框架
  - ray                             — 分布式计算
  - hydra-core                      — 配置管理
  - vllm / sglang                   — 推理引擎

数据处理:
  - datasets (HuggingFace)          — 数据加载
  - pyarrow / pandas                — Parquet 读写

科学计算:
  - sympy                           — 符号数学

评估 & Judge:
  - transformers, torch             — 模型推理
  - httpx                           — 异步 HTTP (LLM judge)

可选:
  - openai                          — LLM judge SDK
  - wandb                           — 训练日志
```

**风险**: pyproject.toml 未声明任何 `dependencies`, 依赖完全靠环境隐式解决。建议补充 `[project.dependencies]` 和 `[project.optional-dependencies]`。

---

## 八、缺失与待完善项

### 8.1 关键缺失

| 优先级 | 项目 | 影响 |
|--------|------|------|
| 🔴 高 | **无单元测试** | 奖励函数/工具逻辑无回归保护 |
| 🔴 高 | **pyproject.toml 无依赖声明** | 无法 `pip install`, 依赖不可复现 |
| 🔴 高 | **无 CI/CD 配置** | 无自动化测试/检查流程 |
| 🟡 中 | **README 仅有标题** | 新开发者无入门指引 |
| 🟡 中 | **无 Docker/环境配置** | 环境搭建完全依赖手动 |
| 🟡 中 | **science_agent_data.py 缺失验证逻辑** | 工具调用轨迹无质量检查 |
| 🟢 低 | **DRY 违规 (见 5.3)** | 维护成本增加, 非阻塞 |

### 8.2 Spec-Workflow 状态

.spec-workflow 目录已初始化但**完全为空**:
- `specs/` — 无需求/设计/任务文档
- `steering/` — 无 product.md / tech.md / structure.md
- `approvals/` — 无审批记录
- `archive/` — 无归档

CLAUDE.md 中描述的项目概述可作为 steering 文档的基础。

---

## 九、推荐行动计划

### 短期 (立即可做)

1. **补充 pyproject.toml 依赖**
   ```toml
   [project.dependencies]
   verl = ">=0.3.0"
   sympy = ">=1.12"
   datasets = ">=2.14"
   torch = ">=2.0"
   transformers = ">=4.35"
   httpx = ">=0.24"
   ```

2. **提取公共工具函数**
   - 创建 `data_preprocess/utils.py`: 统一 JSONL 加载
   - 创建 `tools/sympy_utils.py`: 统一 sympy parser 初始化

3. **编写 README.md** (基于 CLAUDE.md 内容)

### 中期 (1-2 周)

4. **为核心奖励函数添加单元测试**
   - `test_math_step_reward.py`: 测试步骤提取/连贯性验证/答案匹配
   - `test_symbolic_verify.py`: 测试各类验证类型
   - `test_unit_converter.py`: 测试边界值/温度转换

5. **创建 steering 文档** (使用 spec-workflow 模板)
   - `product.md`: 产品目标/用户/成功指标
   - `tech.md`: 技术栈详细说明
   - `structure.md`: 项目结构约定

### 长期 (1 月+)

6. **添加 CI/CD** (GitHub Actions)
   - lint (ruff), type check (mypy), test (pytest)
7. **扩展数据集** — 接入真实数学/物理数据库 (如 FormalGeo, PhysBench)
8. **添加 Docker 支持** — 一键复现训练环境

---

## 十、总结

**tiny-transformer-v2** 是一个架构清晰、设计良好的 AI-for-Science 后训练项目脚手架。其核心优势在于:

- **完整的 verl 集成**: 从数据预处理 → GRPO 训练 → 奖励函数 → 工具调用 → 评估的闭环
- **科学计算深度**: sympy 符号计算 + 单位转换 + 公式验证, 覆盖数学/物理/化学
- **工程鲁棒性**: 子进程隔离、API fallback、超时保护
- **配置驱动**: Hydra 继承机制使实验变体管理清晰

当前处于 **Phase 0 (脚手架完成)** 阶段, 主要待办事项集中在**测试覆盖**、**依赖声明**和**文档完善**。代码本身的逻辑是完整且可运行的——一旦安装 verl 和环境依赖, 即可执行 `bash scripts/launch_train.sh` 启动训练。
