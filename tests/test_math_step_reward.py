"""
tests/math_step_reward_test.py

测试 rewards/math_step_reward.py 中的函数:
- extract_steps: 推理步骤提取
- verify_step_coherence: 步骤连贯性验证
- verify_final_answer: 最终答案验证
- compute_score: 综合奖励计算
"""

import pytest
from rewards.math_step_reward import (
    compute_score,
    extract_steps,
    verify_final_answer,
    verify_step_coherence,
)


class TestExtractSteps:
    def test_numbered_steps(self):
        text = "1. First step.\n2. Therefore second step.\n3. Hence third."
        steps = extract_steps(text)
        assert len(steps) == 3
        assert "First step" in steps[0]

    def test_step_prefix(self):
        text = "Step 1: Define x.\nStep 2: Calculate y."
        steps = extract_steps(text)
        assert len(steps) == 2

    def test_chinese_numbering(self):
        text = "步骤 1: 定义变量。\n步骤 2: 计算导数。"
        steps = extract_steps(text)
        assert len(steps) == 2

    def test_paragraph_split(self):
        text = "First paragraph with some content.\n\nSecond paragraph."
        steps = extract_steps(text)
        assert len(steps) == 2

    def test_sentence_fallback(self):
        text = "Short. Another one that is longer than twenty characters."
        steps = extract_steps(text)
        assert len(steps) >= 1


class TestVerifyStepCoherence:
    def test_with_math_symbols(self):
        score, feedback = verify_step_coherence(
            "Since $x^2 + y^2 = 1$, therefore the point lies on the unit circle.", []
        )
        assert score == 1.0
        assert feedback == "步骤连贯"

    def test_missing_math_no_previous(self):
        score, _ = verify_step_coherence("This is a simple statement.", [])
        assert score == 0.5

    def test_missing_math_with_previous(self):
        score, _ = verify_step_coherence(
            "No math here.", ["Previous step with $x$"]
        )
        assert score == 0.5

    def test_too_short(self):
        score, _ = verify_step_coherence("Short.", ["Previous step with math $x$"])
        assert score == 0.6

    def test_no_reasoning_keywords(self):
        score, _ = verify_step_coherence(
            "The value of $x$ is 5 and $y$ is 10.", []
        )
        assert score == 0.7

    def test_with_chinese_keywords(self):
        score, _ = verify_step_coherence("因此 $x = 5$ 是正确的解。", [])
        assert score == 1.0


class TestVerifyFinalAnswer:
    def test_exact_match(self):
        correct, score = verify_final_answer(
            "Therefore, the answer is 42.", "42"
        )
        assert correct
        assert score > 0

    def test_boxed_match(self):
        correct, score = verify_final_answer(
            "The result is \\boxed{3.14}.", "3.14"
        )
        assert correct
        assert score > 0

    def test_numeric_tolerance(self):
        correct, score = verify_final_answer(
            "The answer is 3.14159265.", "3.1416"
        )
        assert correct

    def test_no_answer_found(self):
        correct, score = verify_final_answer(
            "Just some reasoning without a clear answer.", "42"
        )
        assert not correct
        assert score == 0.0


class TestComputeScore:
    def test_correct_answer_full_score(self):
        result = compute_score(
            data_source="math_proof",
            solution_str=(
                "1. Since $a^2 + b^2 = c^2$, therefore we can substitute.\n"
                "2. Hence the result is $x = 5$.\n"
                "Therefore, the answer is 5."
            ),
            ground_truth="5",
        )
        assert result["score"] > 0.6
        assert result["acc"] is True
        assert "step_scores" in result
        assert "reasoning_quality" in result

    def test_wrong_answer_partial_credit(self):
        result = compute_score(
            data_source="math_proof",
            solution_str=(
                "1. Since $a^2 + b^2 = c^2$, therefore we substitute.\n"
                "2. Hence $x^2 = 25$, so $x = 0$.\n"
                "Therefore, the answer is 0."
            ),
            ground_truth="5",
        )
        assert result["acc"] is False
        assert result["score"] < 0.6

    def test_empty_solution(self):
        result = compute_score(
            data_source="math_proof",
            solution_str="",
            ground_truth="5",
        )
        assert result["score"] == 0.0
        assert result["num_steps"] == 0
        assert result["reasoning_quality"] == 0.0

    def test_with_extra_info(self):
        result = compute_score(
            data_source="math_proof",
            solution_str="1. Since $x=2$, therefore answer is 2.",
            ground_truth="2",
            extra_info={"idx": 0, "split": "train"},
        )
        assert result["acc"] is True
        assert result["score"] > 0.6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
