"""
tests/test_symbolic_verify.py

测试 rewards/symbolic_verify.py 中的函数:
- extract_expression: 表达式提取
- detect_verify_type: 验证类型自动检测
- compute_score: 符号验证奖励计算
"""

import pytest
from rewards.symbolic_verify import (
    compute_score,
    detect_verify_type,
    extract_expression,
)


class TestExtractExpression:
    def test_boxed_extraction(self):
        text = "The answer is \\boxed{x^2 + 2x + 1}."
        result = extract_expression(text, "boxed")
        assert result == "x^2 + 2x + 1"

    def test_final_line_fallback(self):
        text = "Some text.\nx^2 + 2x + 1 = 0"
        result = extract_expression(text, "boxed")
        assert result is not None
        assert "x^2" in result

    def test_chinese_answer_pattern(self):
        text = "经过计算，答案：x^2 + 2x + 1。"
        result = extract_expression(text, "boxed")
        assert result is not None

    def test_no_expression_found(self):
        text = "Just some plain text without math."
        result = extract_expression(text, "boxed")
        assert result is None


class TestDetectVerifyType:
    def test_integral_detection(self):
        assert detect_verify_type("compute the integral of x^2", "") == "integrate"
        assert detect_verify_type("∫ x dx", "") == "integrate"
        assert detect_verify_type("计算不定积分", "") == "integrate"

    def test_differential_equation(self):
        assert detect_verify_type("solve the ODE y'' + y = 0", "") == "diff_eq"
        assert detect_verify_type("解微分方程", "") == "diff_eq"

    def test_matrix_detection(self):
        assert detect_verify_type("find eigenvalues of matrix A", "") == "matrix"
        assert detect_verify_type("计算矩阵的行列式", "") == "matrix"

    def test_default_equality(self):
        assert detect_verify_type("simplify x^2 + 2x + 1", "") == "equality"


class TestComputeScore:
    def test_symbolic_equality_correct(self):
        result = compute_score(
            data_source="math_proof_symbolic",
            solution_str="The simplified expression is \\boxed{x^2 + 2x + 1}.",
            ground_truth="(x + 1)^2",
        )
        assert result["acc"] is True
        assert result["score"] == 1.0

    def test_symbolic_equality_incorrect(self):
        result = compute_score(
            data_source="math_proof_symbolic",
            solution_str="The result is \\boxed{x^2 - 1}.",
            ground_truth="(x + 1)^2",
        )
        assert result["acc"] is False
        assert result["score"] == 0.0

    def test_no_expression_extractable(self):
        result = compute_score(
            data_source="math_proof_symbolic",
            solution_str="Just plain text.",
            ground_truth="x^2",
        )
        assert result["acc"] is False
        assert result["score"] == 0.0

    def test_text_fallback_match(self):
        result = compute_score(
            data_source="math_proof_symbolic",
            solution_str="The answer is \\boxed{x}.",
            ground_truth="x",
        )
        assert result["acc"] is True

    def test_with_verify_type_in_extra_info(self):
        result = compute_score(
            data_source="math_proof_symbolic",
            solution_str="\\boxed{sin(x)^2 + cos(x)^2}",
            ground_truth="1",
            extra_info={"verify_type": "equality"},
        )
        assert result["acc"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
