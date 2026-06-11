"""
Sympy 符号计算工具。

使用 verl 的 @function_tool 装饰器实现无状态符号计算工具。
每个工具自动生成 OpenAI 格式的 tool schema，无需手动定义 JSON。

功能:
- sympy_simplify: 简化代数表达式
- sympy_solve: 求解方程/方程组
- sympy_integrate: 计算积分 (不定积分/定积分)
- sympy_differentiate: 计算导数
- sympy_limit: 计算极限
"""

from typing import Optional

try:
    from verl.tools.function_tool import function_tool
except ImportError:

    def function_tool(func):
        """Fallback decorator when verl is not available."""
        return func

try:
    from .sympy_utils import get_transformations, safe_parse_expr
except ImportError:
    from sympy_utils import get_transformations, safe_parse_expr


@function_tool
def sympy_simplify(
    expression: str, assume_positive: bool = False
) -> dict:
    """使用 Sympy 简化代数表达式。

    Args:
        expression: 要简化的数学表达式，如 "x**2 + 2*x + 1"
        assume_positive: 是否假设变量为正数

    Returns:
        dict: {"simplified": str, "steps": str}
    """
    import sympy as sp

    try:
        expr = safe_parse_expr(expression)
        simplified = sp.simplify(expr)

        if isinstance(simplified, sp.Basic):
            result_str = str(simplified)
        else:
            result_str = str(float(simplified))

        factored = sp.factor(expr)
        steps = f"Simplified: {result_str}"
        if str(factored) != str(simplified):
            steps += f"\nFactored form: {factored}"

        return {"simplified": result_str, "steps": steps}
    except Exception as e:
        return {
            "error": f"Simplification failed: {str(e)}",
            "simplified": expression,
            "steps": f"Error: {str(e)}",
        }


@function_tool
def sympy_solve(
    equation: str,
    variable: str = "x",
    domain: str = "real",
) -> dict:
    """使用 Sympy 求解方程。

    Args:
        equation: 要解的方程，如 "x**2 - 4 = 0" 或 "sin(x) = 0.5"
        variable: 求解的变量名，默认为 "x"
        domain: 求解域，"real" 或 "complex"

    Returns:
        dict: {"solutions": list[str], "num_solutions": int}
    """
    import sympy as sp

    try:
        sym_var = sp.Symbol(variable)

        if "=" in equation and "==" not in equation:
            left, right = equation.split("=", 1)
            eq = sp.Eq(
                safe_parse_expr(left.strip()),
                safe_parse_expr(right.strip()),
            )
        else:
            expr = safe_parse_expr(equation)
            eq = sp.Eq(expr, 0)

        if domain == "real":
            solutions = sp.solve(eq, sym_var, domain=sp.S.Reals)
        else:
            solutions = sp.solve(eq, sym_var)

        sol_strs = [str(s) for s in solutions]

        numeric_sols = []
        for s in solutions:
            try:
                numeric_sols.append(float(s.evalf()))
            except Exception:
                pass

        return {
            "solutions": sol_strs,
            "numeric_approximations": numeric_sols,
            "num_solutions": len(solutions),
        }
    except Exception as e:
        return {
            "error": f"Solving failed: {str(e)}",
            "solutions": [],
            "num_solutions": 0,
        }


@function_tool
def sympy_integrate(
    expression: str,
    variable: str = "x",
    lower_bound: Optional[str] = None,
    upper_bound: Optional[str] = None,
) -> dict:
    """使用 Sympy 计算积分。

    Args:
        expression: 被积函数，如 "sin(x)" 或 "x**2"
        variable: 积分变量，默认为 "x"
        lower_bound: 定积分下限，None 表示不定积分
        upper_bound: 定积分上限，None 表示不定积分

    Returns:
        dict: {"result": str, "is_definite": bool, "steps": str}
    """
    import sympy as sp

    try:
        sym_var = sp.Symbol(variable)
        expr = safe_parse_expr(expression)

        if lower_bound is not None and upper_bound is not None:
            lb = safe_parse_expr(lower_bound)
            ub = safe_parse_expr(upper_bound)
            result = sp.integrate(expr, (sym_var, lb, ub))
            indefinite = sp.integrate(expr, sym_var)
            is_definite = True
            steps = f"Antiderivative: {indefinite}\nEvaluated: F({ub}) - F({lb}) = {result}"
        else:
            result = sp.integrate(expr, sym_var)
            is_definite = False
            steps = f"Integral: ∫({expression}) d{variable} = {result}"

        try:
            numeric_val = float(result.evalf())
            return {
                "result": str(result),
                "numeric_value": numeric_val,
                "is_definite": is_definite,
                "steps": steps,
            }
        except Exception:
            return {
                "result": str(result),
                "is_definite": is_definite,
                "steps": steps,
            }
    except Exception as e:
        return {
            "error": f"Integration failed: {str(e)}",
            "result": expression,
            "is_definite": lower_bound is not None,
            "steps": f"Error: {str(e)}",
        }


@function_tool
def sympy_differentiate(
    expression: str,
    variable: str = "x",
    order: int = 1,
) -> dict:
    """使用 Sympy 计算导数。

    Args:
        expression: 要求导的函数，如 "x**3 + 2*x"
        variable: 求导变量，默认为 "x"
        order: 求导阶数，默认为 1 (一阶导数)

    Returns:
        dict: {"result": str, "order": int}
    """
    import sympy as sp

    try:
        sym_var = sp.Symbol(variable)
        expr = safe_parse_expr(expression)
        result = sp.diff(expr, sym_var, order)

        return {
            "result": str(result),
            "order": order,
        }
    except Exception as e:
        return {
            "error": f"Differentiation failed: {str(e)}",
            "result": expression,
            "order": order,
        }


@function_tool
def sympy_limit(
    expression: str,
    variable: str = "x",
    point: str = "oo",
    direction: str = "+",
) -> dict:
    """使用 Sympy 计算极限。

    Args:
        expression: 要求极限的表达式，如 "sin(x)/x"
        variable: 变量名，默认为 "x"
        point: 趋近点，如 "0" 或 "oo" (无穷大)
        direction: 方向，"+" 或 "-"

    Returns:
        dict: {"result": str, "numeric_value": Optional[float]}
    """
    import sympy as sp

    try:
        sym_var = sp.Symbol(variable)
        expr = safe_parse_expr(expression)

        if point == "oo":
            limit_point = sp.oo
        elif point == "-oo":
            limit_point = -sp.oo
        else:
            limit_point = safe_parse_expr(point)

        result = sp.limit(expr, sym_var, limit_point, dir=direction)

        result_dict = {"result": str(result)}

        try:
            result_dict["numeric_value"] = float(result.evalf())
        except Exception:
            result_dict["numeric_value"] = None

        return result_dict
    except Exception as e:
        return {
            "error": f"Limit calculation failed: {str(e)}",
            "result": expression,
            "numeric_value": None,
        }
