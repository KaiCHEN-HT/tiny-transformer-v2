"""
Sympy 解析公共工具。

统一 sympy 表达式解析的 transformations 配置，
避免在多处重复初始化。
"""

from functools import lru_cache

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
        implicit_multiplication_application,
    )
except ImportError:
    sp = None
    parse_expr = None
    standard_transformations = None
    implicit_multiplication_application = None


@lru_cache(maxsize=1)
def get_transformations():
    """获取标准 sympy 解析 transformations (含隐式乘法)。

    使用 lru_cache 确保只计算一次。
    """
    if standard_transformations is None:
        raise ImportError("sympy is required for get_transformations()")
    return standard_transformations + (implicit_multiplication_application,)


def safe_parse_expr(expression: str):
    """安全解析数学表达式。

    Args:
        expression: 数学表达式字符串

    Returns:
        sympy 表达式

    Raises:
        ValueError: 解析失败时
        ImportError: sympy 未安装时
    """
    if parse_expr is None:
        raise ImportError("sympy is required for safe_parse_expr()")
    transformations = get_transformations()
    try:
        return parse_expr(expression, transformations=transformations)
    except Exception as e:
        raise ValueError(f"Failed to parse '{expression}': {e}") from e


def get_symbol(name: str):
    """创建 sympy 符号变量。"""
    if sp is None:
        raise ImportError("sympy is required for get_symbol()")
    return sp.Symbol(name)
