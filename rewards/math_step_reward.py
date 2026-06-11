"""
逐步数学推理验证奖励函数。

对模型生成的数学证明进行逐步验证，支持部分得分 (partial credit)。

使用方式:
    reward.custom_reward_function.path=rewards/math_step_reward.py
    reward.custom_reward_function.name=compute_score

返回格式:
    dict: {"score": float, "step_scores": list[float], "acc": bool,
           "reasoning_quality": float, "format_score": float}
"""

import re
from typing import Any


def extract_steps(text: str) -> list[str]:
    """从生成的文本中提取推理步骤。

    按以下模式拆分:
    - 编号: "1.", "Step 1:", "步骤 1:"
    - 段落之间的空行
    """
    # 先尝试按数字编号拆分
    numbered_pattern = re.split(
        r"\n\s*(?:\d+[.\)]\s*|Step\s+\d+[:\s]|步骤\s*\d+[:\s])",
        text,
    )
    if len(numbered_pattern) > 1:
        return [s.strip() for s in numbered_pattern if s.strip()]

    # 按空行拆分
    para_pattern = re.split(r"\n\s*\n", text)
    if len(para_pattern) > 1:
        return [s.strip() for s in para_pattern if s.strip()]

    # 按句子拆分 (fallback)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def verify_step_coherence(
    step: str, previous_steps: list[str]
) -> tuple[float, str]:
    """验证单个推理步骤的连贯性。

    返回 (分数, 反馈)。
    """
    feedback = ""

    # 检查是否包含数学符号或公式
    has_math = bool(
        re.search(r"[\\$\(][a-zA-Z0-9\^_{}+*/\-=<>\(\)\\]+", step)
        or re.search(r"[∀-⋿⟀-⟯]", step)
    )
    if not has_math and len(previous_steps) > 0:
        feedback += "缺少数学符号/公式;"
        return 0.5, feedback

    # 检查步骤长度 (太短可能不够详细)
    if len(step) < 30 and "therefore" not in step.lower():
        feedback += "步骤过于简略;"
        return 0.6, feedback

    # 检查是否包含结论性关键词 (表明有推理)
    reasoning_keywords = [
        "therefore",
        "hence",
        "thus",
        "because",
        "since",
        "implies",
        "所以",
        "因此",
        "因为",
        "由",
    ]
    has_reasoning = any(kw in step.lower() for kw in reasoning_keywords)
    if not has_reasoning:
        feedback += "缺少推理连接词;"
        return 0.7, feedback

    return 1.0, "步骤连贯"


def verify_final_answer(
    solution_str: str, ground_truth: str
) -> tuple[bool, float]:
    """验证最终答案是否正确。"""
    # 提取答案部分
    answer_patterns = [
        r"(?:answer|答案|QED|证明完毕|Therefore)\s*[：:]\s*(.+?)(?:\n|$)",
        r"\\boxed\{([^}]+)\}",
        r"(?:^|\n)(?:Thus|Therefore|Hence)\s*,?\s*(.+?)(?:\.|$)",
        r"(?:^|\n)(?:所以|因此|综上)\s*,?\s*(.+?)(?:。|$)",
    ]

    extracted = None
    for pattern in answer_patterns:
        match = re.search(pattern, solution_str, re.IGNORECASE)
        if match:
            extracted = match.group(1).strip()
            break

    if extracted is None:
        # 取最后一段作为答案
        steps = extract_steps(solution_str)
        if steps:
            extracted = steps[-1].strip()

    if extracted is None:
        return False, 0.0

    # 简单的字符串匹配 + 数值容差
    extracted_clean = re.sub(r"\s+", "", extracted.lower())
    truth_clean = re.sub(r"\s+", "", ground_truth.lower())

    if extracted_clean == truth_clean:
        return True, 1.0

    # 数值匹配 (允许小误差)
    extracted_nums = re.findall(r"-?\d+\.?\d*", extracted)
    truth_nums = re.findall(r"-?\d+\.?\d*", ground_truth)

    if extracted_nums and truth_nums:
        try:
            e_val = float(extracted_nums[-1])
            t_val = float(truth_nums[-1])
            if abs(e_val - t_val) < 1e-4:
                return True, 1.0
            elif abs(e_val - t_val) / (abs(t_val) + 1e-8) < 0.01:
                return True, 0.9
        except ValueError:
            pass

    return False, 0.0


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> dict[str, Any]:
    """主奖励计算函数。

    verl 会调用此函数，传入模型生成的 solution 和 ground_truth。

    Args:
        data_source: 数据集名称 (如 "math_proof", "math_proof_symbolic")
        solution_str: 模型生成的解答文本
        ground_truth: 正确答案
        extra_info: 额外信息 (可选)

    Returns:
        dict: 包含 score, step_scores, acc, reasoning_quality, format_score
    """
    extra_info = extra_info or {}

    # 1. 格式得分
    format_score = min(1.0, len(solution_str) / 200.0)

    # 2. 提取并验证推理步骤
    steps = extract_steps(solution_str)

    step_scores = []
    for i, step in enumerate(steps):
        score, _ = verify_step_coherence(step, steps[:i])
        step_scores.append(score)

    if step_scores:
        reasoning_quality = sum(step_scores) / len(step_scores)
    else:
        reasoning_quality = 0.0

    # 3. 验证最终答案
    answer_correct, answer_score = verify_final_answer(
        solution_str, ground_truth
    )

    # 4. 综合分数
    # 基础分: 格式 + 推理质量
    base_score = 0.15 * format_score + 0.25 * reasoning_quality
    # 答案正确获得高奖励
    answer_bonus = 0.6 if answer_correct else 0.0

    # 无正确答案时，推理质量仍然有分 (鼓励过程正确)
    total_score = base_score + answer_bonus

    return {
        "score": total_score,
        "step_scores": step_scores,
        "acc": answer_correct,
        "reasoning_quality": reasoning_quality,
        "format_score": format_score,
        "num_steps": len(steps),
    }
