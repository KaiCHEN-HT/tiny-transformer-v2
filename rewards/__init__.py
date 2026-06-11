"""
自定义奖励函数包。

提供 AI-for-Science 项目所需的奖励函数：
- math_step_reward: 逐步数学推理验证
- symbolic_verify:  符号计算等价性验证
- science_judge:    LLM-as-judge 科学推理质量评估

使用方式 (Hydra 配置覆盖):
    reward.custom_reward_function.path=rewards/math_step_reward.py
    reward.custom_reward_function.name=compute_score
"""

from .math_step_reward import compute_score as math_step_score
from .symbolic_verify import compute_score as symbolic_score
from .science_judge import compute_score as science_judge_score

__all__ = [
    "math_step_score",
    "symbolic_score",
    "science_judge_score",
]
