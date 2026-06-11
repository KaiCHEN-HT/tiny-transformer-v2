"""
数学推理基准评估。

评估训练好的模型在标准数学基准上的表现:
- MATH-500 (经典测试集)
- AIME 2024 (竞赛级)
- GSM8K (基础数学推理)

使用 verl 的推理接口进行批量评估。
"""

import argparse
import json
import os
import re
from typing import Any

from datasets import load_dataset


def load_math500() -> list[dict]:
    """加载 MATH-500 测试集。"""
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [
        {
            "problem": item["problem"],
            "answer": item["answer"],
            "source": "MATH-500",
        }
        for item in dataset
    ]


def load_gsm8k_test() -> list[dict]:
    """加载 GSM8K 测试集。"""
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    return [
        {
            "problem": item["question"],
            "answer": item["answer"],
            "source": "GSM8K",
        }
        for item in dataset
    ]


def extract_boxed_answer(text: str) -> str | None:
    """从 \\boxed{...} 中提取答案。"""
    match = re.search(r"\\boxed\{([^}]+)\}", text)
    if match:
        return match.group(1).strip()
    return None


def extract_numeric_answer(text: str) -> str | None:
    """提取数值答案。"""
    # "#### 42" pattern (GSM8K)
    match = re.search(r"####\s*(.+)", text)
    if match:
        return match.group(1).strip()
    # 最后一个数字
    nums = re.findall(r"-?\d+\.?\d*", text)
    if nums:
        return nums[-1]
    return None


def normalize_answer(answer: str) -> str:
    """标准化答案用于比较。"""
    return re.sub(r"\s+", "", str(answer).lower())


def evaluate_math(
    model_path: str,
    benchmark: str = "math500",
    max_samples: int | None = None,
    output_dir: str = "eval_results/math",
) -> dict[str, Any]:
    """
    评估数学基准。

    Args:
        model_path: 模型 checkpoint 路径
        benchmark: 基准名称 (math500, gsm8k, aime)
        max_samples: 最大样本数 (None = 全部)
        output_dir: 结果输出目录

    Returns:
        dict: 包含 accuracy, correct, total, per_problem 结果
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    os.makedirs(output_dir, exist_ok=True)

    # 加载数据集
    match benchmark:
        case "math500":
            problems = load_math500()
            answer_extractor = extract_boxed_answer
        case "gsm8k":
            problems = load_gsm8k_test()
            answer_extractor = extract_numeric_answer
        case _:
            raise ValueError(f"Unknown benchmark: {benchmark}")

    if max_samples:
        problems = problems[:max_samples]

    print(f"Evaluating {benchmark} on {len(problems)} problems")

    # 加载模型和 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    if torch.cuda.is_available():
        model = model.cuda()

    results = []
    correct = 0

    for i, prob in enumerate(problems):
        prompt = (
            f"<|im_start|>user\n{prob['problem']}\n"
            f"Please solve this problem step by step and put your final answer in \\boxed{{}}."
            f"<|im_end|>\n<|im_start|>assistant\n"
        )

        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=8192,
                temperature=0.0,
                do_sample=False,
            )

        response = tokenizer.decode(
            outputs[0][len(inputs["input_ids"][0]):],
            skip_special_tokens=True,
        )

        predicted = answer_extractor(response)
        if predicted is None:
            predicted = response.strip()

        is_correct = normalize_answer(predicted) == normalize_answer(
            prob["answer"]
        )

        if is_correct:
            correct += 1

        results.append(
            {
                "problem": prob["problem"],
                "ground_truth": prob["answer"],
                "predicted": predicted,
                "correct": is_correct,
                "raw_response": response[:500] + "...",  # 截断
            }
        )

        if (i + 1) % 10 == 0:
            print(
                f"  Progress: {i+1}/{len(problems)}, Current Acc: {correct/(i+1):.3f}"
            )

    accuracy = correct / len(problems) if problems else 0

    # 保存结果
    output_path = os.path.join(output_dir, f"{benchmark}_results.json")
    report = {
        "benchmark": benchmark,
        "model_path": model_path,
        "total": len(problems),
        "correct": correct,
        "accuracy": accuracy,
        "results": results,
    }
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"  Benchmark: {benchmark}")
    print(f"  Total:     {len(problems)}")
    print(f"  Correct:   {correct}")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"{'='*50}")
    print(f"Results saved to {output_path}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate math reasoning benchmarks"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model checkpoint.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="math500",
        choices=["math500", "gsm8k"],
        help="Which benchmark to evaluate.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Max samples (for quick testing).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="eval_results/math",
        help="Output directory for results.",
    )
    args = parser.parse_args()

    evaluate_math(
        model_path=args.model_path,
        benchmark=args.benchmark,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
