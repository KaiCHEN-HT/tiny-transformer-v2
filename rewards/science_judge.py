"""
LLM-as-Judge 科学推理质量评估。

使用外部 LLM 评估科学推理的:
- 逻辑连贯性 (logical coherence)
- 公式正确性 (formula correctness)
- 结论合理性 (conclusion validity)

支持异步调用 (参考 verl 的 async compute_score 模式)。

使用方式:
    reward.custom_reward_function.path=rewards/science_judge.py
    reward.custom_reward_function.name=compute_score

依赖: httpx (异步 HTTP), openai (SDK 调用)
"""

import json
import os
import re
from typing import Any


JUDGE_PROMPT_TEMPLATE = """You are a senior scientific reviewer. Evaluate the following solution against the ground truth.

## Question context
{extra_info}

## Ground truth
{ground_truth}

## Model's solution
{solution}

## Evaluation criteria
1. **Logical Coherence** (0-1): Is the reasoning logically sound and well-structured?
2. **Formula Correctness** (0-1): Are all formulas correctly applied and calculated?
3. **Conclusion Validity** (0-1): Does the final answer match the ground truth?

Output your evaluation in JSON format:
```json
{{
    "logical_coherence": <0-1 float>,
    "formula_correctness": <0-1 float>,
    "conclusion_validity": <0-1 float>,
    "overall_score": <0-1 float>,
    "feedback": "<brief feedback in English>"
}}
```
"""


def _parse_judge_response(response_text: str) -> dict:
    """解析 judge 返回的 JSON。"""
    json_match = re.search(
        r"```(?:json)?\s*([\s\S]*?)```", response_text
    )
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    return {
        "logical_coherence": 0.5,
        "formula_correctness": 0.5,
        "conclusion_validity": 0.5,
        "overall_score": 0.5,
        "feedback": "Failed to parse judge response",
        "raw": response_text,
    }


async def _call_judge_async(
    solution_str: str,
    ground_truth: str,
    extra_info: dict,
    api_key: str | None = None,
    api_base: str | None = None,
    judge_model: str = "gpt-4o-mini",
) -> dict:
    """异步调用 LLM judge。"""
    import httpx

    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    api_base = api_base or os.environ.get(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    )

    if not api_key:
        return {
            "logical_coherence": 0.5,
            "formula_correctness": 0.5,
            "conclusion_validity": 0.5,
            "overall_score": 0.5,
            "feedback": "No API key configured for LLM judge",
        }

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        solution=solution_str,
        ground_truth=ground_truth,
        extra_info=json.dumps(extra_info, ensure_ascii=False),
    )

    payload = {
        "model": judge_model,
        "messages": [
            {
                "role": "system",
                "content": "You are a scientific reviewer evaluating solutions. Always respond in JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(
                f"{api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            return _parse_judge_response(content)
        except Exception as e:
            return {
                "logical_coherence": 0.5,
                "formula_correctness": 0.5,
                "conclusion_validity": 0.5,
                "overall_score": 0.5,
                "feedback": f"Judge API error: {str(e)}",
            }


def _call_judge_sync(
    solution_str: str,
    ground_truth: str,
    extra_info: dict,
    api_key: str,
    api_base: str,
    judge_model: str,
) -> dict:
    """同步回退: 使用简单的启发式评分。"""
    score = 0.5

    # 长度检查
    if len(solution_str) > 100:
        score += 0.1

    # 公式检查
    formula_count = len(
        re.findall(
            r"[\\$\(][a-zA-Z0-9\^_{}+*/\-=<>\(\)\\]+", solution_str
        )
    )
    if formula_count > 2:
        score += 0.1

    # 答案匹配
    sol_clean = re.sub(r"\s+", "", solution_str.lower())
    truth_clean = re.sub(r"\s+", "", ground_truth.lower())
    if truth_clean in sol_clean:
        score += 0.3

    return {
        "logical_coherence": min(1.0, score + 0.1),
        "formula_correctness": min(1.0, score),
        "conclusion_validity": min(1.0, score + 0.1),
        "overall_score": min(1.0, score),
        "feedback": "Heuristic scoring (no LLM judge API configured)",
    }


async def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> dict[str, Any]:
    """科学推理质量评估 (异步)。

    优先使用 LLM judge，fallback 到启发式评分。

    Args:
        data_source: 数据集名称
        solution_str: 模型生成的解答
        ground_truth: 正确答案
        extra_info: 额外信息

    Returns:
        dict: 包含 score, logical_coherence, formula_correctness,
              conclusion_validity, 等
    """
    extra_info = extra_info or {}

    api_key = extra_info.get("judge_api_key")
    api_base = extra_info.get("judge_api_base")

    try:
        result = await _call_judge_async(
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            api_key=api_key,
            api_base=api_base,
        )
    except Exception:
        result = _call_judge_sync(
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            api_key="",
            api_base="",
            judge_model="gpt-4o-mini",
        )

    return {
        "score": result.get("overall_score", 0.5),
        "acc": result.get("overall_score", 0.5) > 0.7,
        "logical_coherence": result.get("logical_coherence", 0.5),
        "formula_correctness": result.get("formula_correctness", 0.5),
        "conclusion_validity": result.get("conclusion_validity", 0.5),
        "feedback": result.get("feedback", ""),
    }
