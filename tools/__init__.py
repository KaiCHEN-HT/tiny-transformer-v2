"""
科学计算工具包。

使用 verl 的 @function_tool 装饰器实现无状态科学计算工具。

工具列表:
- sympy_calc:   符号计算工具 (简化、求解、积分、微分、极限)
- unit_converter: 科学单位转换
- formula_verifier: 公式等价性验证

配置方式:
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.function_tool_path=tools/sympy_calc.py
"""

from .sympy_calc import (
    sympy_differentiate,
    sympy_integrate,
    sympy_limit,
    sympy_simplify,
    sympy_solve,
)
from .unit_converter import convert_units, list_unit_categories
from .formula_verifier import verify_formula_equivalence, verify_numerical

__all__ = [
    "sympy_simplify",
    "sympy_solve",
    "sympy_integrate",
    "sympy_differentiate",
    "sympy_limit",
    "convert_units",
    "list_unit_categories",
    "verify_formula_equivalence",
    "verify_numerical",
]
