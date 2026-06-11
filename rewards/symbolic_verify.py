"""
符号计算验证奖励函数。

使用 sympy 进行数学表达式的符号等价性验证，支持:
- 不定积分、定积分验证
- 微分方程验证
- 代数等式验证
- 矩阵运算验证

参考 verl 内置 prime_math/__init__.py 的 subprocess + timeout 模式。

使用方式:
    reward.custom_reward_function.path=rewards/symbolic_verify.py
    reward.custom_reward_function.name=compute_score

依赖: sympy
"""

import multiprocessing
import re
from typing import Any


def _sympy_verify_worker(
    expression: str,
    ground_truth: str,
    verify_type: str,
    result_queue: multiprocessing.Queue,
) -> None:
    """在子进程中运行 sympy 验证，避免主进程被阻塞或崩溃。"""
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            parse_expr,
            standard_transformations,
            implicit_multiplication_application,
        )

        transformations = standard_transformations + (
            implicit_multiplication_application,
        )

        expr = parse_expr(expression, transformations=transformations)
        truth = parse_expr(ground_truth, transformations=transformations)

        if verify_type == "equality":
            # 代数等式验证
            simplified = sp.simplify(expr - truth)
            result_queue.put(
                {"correct": simplified == 0, "simplified": str(simplified)}
            )
        elif verify_type == "integrate":
            # 积分验证: 对声称的答案求导，检查是否等于原函数
            x = sp.Symbol("x")
            derivative = sp.diff(expr, x)
            diff = sp.simplify(derivative - truth)
            result_queue.put(
                {"correct": diff == 0, "derivative": str(derivative)}
            )
        elif verify_type == "diff_eq":
            # 微分方程验证: 代入方程检查是否成立
            simplified = sp.simplify(expr - truth)
            result_queue.put(
                {"correct": abs(float(simplified.evalf())) < 1e-8
                 if simplified.is_Number else simplified == 0,
                 "simplified": str(simplified)}
            )
        elif verify_type == "matrix":
            # 矩阵运算验证
            result_queue.put(
                {"correct": expr.equals(truth),
                 "simplified": str(expr)}
            )
        else:
            # 默认: 符号化简后比较
            simplified = sp.simplify(expr - truth)
            result_queue.put(
                {"correct": simplified == 0, "simplified": str(simplified)}
            )
    except Exception as e:
        result_queue.put({"correct": False, "error": str(e)})


def extract_expression(
    text: str, pattern_type: str = "boxed"
) -> str | None:
    """从生成的文本中提取数学表达式。

    支持模式:
    - boxed: \\boxed{...}
    - final: 最后一行的公式
    - answer: "答案是" 之后的表达式
    """
    if pattern_type == "boxed":
        match = re.search(r"\\boxed\{([^}]+)\}", text)
        if match:
            return match.group(1).strip()

    match = re.search(r"(?:答案|结果|result)[：:=]\s*(.+?)(?:\n|$)", text)
    if match:
        return match.group(1).strip()

    lines = text.strip().split("\n")
    for line in reversed(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            # 包含数学符号的行
            if re.search(r"[=+\-*/^()\\\[\]]", stripped):
                return stripped

    return None


def detect_verify_type(
    solution_str: str, data_source: str
) -> str:
    """根据内容自动判断验证类型。"""
    lowered = solution_str.lower()

    if any(
        kw in lowered
        for kw in ["integrate", "integral", "∫", "积分", "antiderivative"]
    ):
        return "integrate"

    if any(
        kw in lowered
        for kw in [
            "differential equation",
            "ode",
            "pde",
            "微分方程",
        ]
    ):
        return "diff_eq"

    if any(
        kw in lowered
        for kw in ["matrix", "eigenvalue", "determinant", "矩阵", "特征值"]
    ):
        return "matrix"

    return "equality"


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> dict[str, Any]:
    """符号验证主函数。

    Args:
        data_source: 数据集名称
        solution_str: 模型生成的解答
        ground_truth: 正确答案
        extra_info: 额外信息 (可包含 verify_type)

    Returns:
        dict: score (0 或 1), 验证详情
    """
    extra_info = extra_info or {}

    # 提取表达式
    expression = extract_expression(solution_str, "boxed")
    if expression is None:
        expression = extract_expression(solution_str, "final")
    if expression is None:
        # 拿最后有数学符号的一行
        for line in reversed(solution_str.split("\n")):
            if re.search(r"[=+\-*/^()]", line):
                expression = line.strip()
                break

    if expression is None:
        return {"score": 0.0, "acc": False, "error": "无法提取表达式"}

    # 判断验证类型
    verify_type = extra_info.get("verify_type") or detect_verify_type(
        solution_str, data_source
    )

    # subprocess + timeout 执行 sympy 验证
    result_queue: multiprocessing.Queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_sympy_verify_worker,
        args=(expression, ground_truth, verify_type, result_queue),
    )
    process.start()
    process.join(timeout=10)  # 10 秒超时

    if process.is_alive():
        process.terminate()
        process.join()
        return {
            "score": 0.0,
            "acc": False,
            "error": "sympy 验证超时",
            "verify_type": verify_type,
        }

    try:
        result = result_queue.get_nowait()
    except Exception:
        return {
            "score": 0.0,
            "acc": False,
            "error": "无法获取验证结果",
            "verify_type": verify_type,
        }

    correct = result.get("correct", False)

    # 也检查纯文本匹配 (fallback)
    if not correct:
        expr_clean = re.sub(r"\s+", "", expression)
        truth_clean = re.sub(r"\s+", "", ground_truth)
        if expr_clean == truth_clean:
            correct = True

    return {
        "score": 1.0 if correct else 0.0,
        "acc": correct,
        "verify_type": verify_type,
        "expression": expression,
        "details": result,
    }
