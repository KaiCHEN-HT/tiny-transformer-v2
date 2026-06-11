"""
公式等价性验证工具。

使用 verl 的 @function_tool 装饰器实现公式验证。

功能:
- verify_formula_equivalence: 使用 sympy 验证两个公式是否等价
- verify_numerical: 数值代入验证 (当符号验证失败时使用)
"""

try:
    from verl.tools.function_tool import function_tool
except ImportError:

    def function_tool(func):
        return func

try:
    from .sympy_utils import get_transformations, safe_parse_expr
except ImportError:
    from sympy_utils import get_transformations, safe_parse_expr


@function_tool
def verify_formula_equivalence(
    formula1: str,
    formula2: str,
    domain_description: str = "real",
) -> dict:
    """验证两个数学公式是否等价。

    使用 sympy 符号计算比较两个表达式，支持代数变换后的等价判定。

    Args:
        formula1: 第一个公式，如 "sin(x)**2 + cos(x)**2"
        formula2: 第二个公式，如 "1"
        domain_description: 定义域描述，"real" (实数) 或 "complex" (复数)

    Returns:
        dict: {"equivalent": bool, "difference": str, "method": str}
    """
    import sympy as sp

    try:
        expr1 = safe_parse_expr(formula1)
        expr2 = safe_parse_expr(formula2)

        # 方法 1: 差简化
        diff = sp.simplify(expr1 - expr2)
        try:
            if diff == 0:
                return {
                    "equivalent": True,
                    "difference": "0",
                    "method": "symbolic_simplification",
                }
        except Exception:
            pass

        # 方法 2: 比值简化
        try:
            ratio = sp.simplify(expr1 / expr2)
            if ratio == 1:
                return {
                    "equivalent": True,
                    "difference": "0 (ratio=1)",
                    "method": "ratio_simplification",
                }
        except Exception:
            pass

        # 方法 3: 数值采样验证
        vars = sorted(expr1.free_symbols | expr2.free_symbols, key=str)
        if vars:
            test_values = [
                -2.0,
                -1.0,
                -0.5,
                0.1,
                0.5,
                1.0,
                2.0,
                3.14159,
            ]
            max_error = 0.0
            for var in vars:
                for val in test_values:
                    try:
                        subs1 = float(
                            expr1.subs(var, val).evalf()
                        )
                        subs2 = float(
                            expr2.subs(var, val).evalf()
                        )
                        error = abs(subs1 - subs2) / (
                            abs(subs2) + 1e-10
                        )
                        max_error = max(max_error, error)
                    except Exception:
                        continue

            if max_error < 1e-10:
                return {
                    "equivalent": True,
                    "difference": str(diff),
                    "method": "numerical_verification",
                    "max_relative_error": max_error,
                }
            else:
                return {
                    "equivalent": False,
                    "difference": str(diff),
                    "method": "numerical_verification",
                    "max_relative_error": max_error,
                }
        else:
            # 无自由变量，直接数值比较
            try:
                val1 = float(expr1.evalf())
                val2 = float(expr2.evalf())
                if abs(val1 - val2) < 1e-10:
                    return {
                        "equivalent": True,
                        "difference": str(diff),
                        "method": "numerical_eval",
                    }
                else:
                    return {
                        "equivalent": False,
                        "difference": str(diff),
                        "method": "numerical_eval",
                        "value1": val1,
                        "value2": val2,
                    }
            except Exception:
                pass

        return {
            "equivalent": False,
            "difference": str(diff),
            "method": "symbolic_simplification",
        }

    except Exception as e:
        return {
            "equivalent": False,
            "error": f"Verification failed: {str(e)}",
            "method": "failed",
        }


@function_tool
def verify_numerical(
    expression: str,
    variable_values: str,
) -> dict:
    """将数值代入表达式进行计算验证。

    用于验证推导出的公式在特定数值下是否与预期一致。

    Args:
        expression: 数学表达式，如 "x**2 + y**2"
        variable_values: 变量值，JSON 格式，如 '{"x": 3, "y": 4}'

    Returns:
        dict: {"result": float, "expression": str}
    """
    import json

    import sympy as sp

    try:
        expr = safe_parse_expr(expression)
        values = json.loads(variable_values)

        subs_dict = {}
        for var_name, val in values.items():
            subs_dict[sp.Symbol(var_name)] = val

        result = float(expr.evalf(subs=subs_dict))

        return {
            "result": result,
            "expression": expression,
            "evaluated_at": str(subs_dict),
        }
    except Exception as e:
        return {
            "error": f"Numerical evaluation failed: {str(e)}",
            "result": None,
        }
