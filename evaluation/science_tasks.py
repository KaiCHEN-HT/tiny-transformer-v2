"""
科学任务评估。

评估训练好的模型在科学领域任务上的表现:
- 物理推理 (PhysBench 子集)
- 化学计算 (平衡方程、热力学)
- 符号计算 (积分、微分方程)

使用 verl 推理接口进行批量评估。
"""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


# ─── 内置科学问题示例 ───
SCIENCE_EVAL_TASKS = {
    "physics": [
        {
            "problem": "A particle moves in a circle of radius 2m at constant speed 4m/s. "
            "Find the magnitude of its acceleration.",
            "answer": "8 m/s^2",
            "topic": "mechanics",
            "domain": "physics",
        },
        {
            "problem": "A Carnot engine operates between 500K and 300K. "
            "What is its maximum efficiency?",
            "answer": "40%",
            "topic": "thermodynamics",
            "domain": "physics",
        },
        {
            "problem": "An electron (charge -1.6e-19 C) moves at 2e7 m/s perpendicular "
            "to a 0.5 T magnetic field. Find the magnitude of the Lorentz force.",
            "answer": "1.6e-12 N",
            "topic": "electromagnetism",
            "domain": "physics",
        },
        {
            "problem": "A photon has wavelength 400 nm. Calculate its energy in eV. "
            "(h = 4.136e-15 eV·s, c = 3e8 m/s)",
            "answer": "3.10 eV",
            "topic": "quantum",
            "domain": "physics",
        },
        {
            "problem": "Two charges q1 = 3e-6 C and q2 = -2e-6 C are 0.1 m apart. "
            "Find the magnitude of the force between them. (k = 8.99e9 N·m^2/C^2)",
            "answer": "5.39 N",
            "topic": "electromagnetism",
            "domain": "physics",
        },
    ],
    "chemistry": [
        {
            "problem": "Balance the equation: Fe + O2 -> Fe2O3",
            "answer": "4Fe + 3O2 -> 2Fe2O3",
            "topic": "stoichiometry",
            "domain": "chemistry",
        },
        {
            "problem": "Calculate the pH of a 0.001 M HCl solution.",
            "answer": "3",
            "topic": "acid_base",
            "domain": "chemistry",
        },
        {
            "problem": "Find the equilibrium constant K for the reaction "
            "2NO2 <=> N2O4 at 298K if ΔG° = -4.73 kJ/mol. (R = 8.314 J/mol·K)",
            "answer": "6.75",
            "topic": "thermodynamics",
            "domain": "chemistry",
        },
    ],
    "symbolic_math": [
        {
            "problem": "Find the derivative of f(x) = x^3 * sin(x).",
            "answer": "3x^2*sin(x) + x^3*cos(x)",
            "topic": "calculus",
            "domain": "mathematics",
        },
        {
            "problem": "Evaluate the indefinite integral of 1/(1 + x^2) dx.",
            "answer": "arctan(x)",
            "topic": "calculus",
            "domain": "mathematics",
        },
        {
            "problem": "Compute the limit: lim_{x->0} (sin(3x) / x).",
            "answer": "3",
            "topic": "calculus",
            "domain": "mathematics",
        },
        {
            "problem": "Find the eigenvalues of the 2x2 matrix [[2, 1], [1, 2]].",
            "answer": "1, 3",
            "topic": "linear_algebra",
            "domain": "mathematics",
        },
    ],
    "science_agent": [
        {
            "problem": "A sample of gas occupies 2.0 L at 1.0 atm and 273 K. "
            "How many moles of gas are present? (R = 0.0821 L·atm/mol·K)",
            "answer": "0.0893 mol",
            "topic": "ideal_gas_law",
            "domain": "general_science",
        },
        {
            "problem": "Derive the escape velocity from Earth. "
            "Mass of Earth = 5.97e24 kg, radius = 6.37e6 m, G = 6.67e-11.",
            "answer": "1.12e4 m/s",
            "topic": "gravity",
            "domain": "physics",
        },
    ],
}


def normalize_science_answer(answer: str) -> str:
    """标准化科学答案。"""
    return re.sub(r"\s+", "", str(answer).lower())


def check_science_answer(
    predicted: str, ground_truth: str, tolerance: float = 0.01
) -> bool:
    """检查科学答案是否正确，支持数值容差。"""
    pred_norm = normalize_science_answer(predicted)
    truth_norm = normalize_science_answer(ground_truth)

    if pred_norm == truth_norm:
        return True

    # 数值比较
    pred_nums = re.findall(r"-?\d+\.?\d*", predicted)
    truth_nums = re.findall(r"-?\d+\.?\d*", ground_truth)

    if pred_nums and truth_nums:
        try:
            p_val = float(pred_nums[-1])
            t_val = float(truth_nums[-1])
            return abs(p_val - t_val) / (abs(t_val) + 1e-10) < tolerance
        except (ValueError, IndexError):
            pass

    return False


def evaluate_single_problem(
    problem: dict,
    model,
    tokenizer,
    device: str,
) -> dict:
    """评估单个科学问题。"""
    import torch

    prompt = (
        f"<|im_start|>user\n{problem['problem']}\n"
        f"Please solve this step by step and provide the final answer."
        f"<|im_end|>\n<|im_start|>assistant\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=4096,
            temperature=0.0,
            do_sample=False,
        )

    response = tokenizer.decode(
        outputs[0][len(inputs["input_ids"][0]):],
        skip_special_tokens=True,
    )

    # 提取答案
    boxed_match = re.search(r"\\boxed\{([^}]+)\}", response)
    predicted = (
        boxed_match.group(1).strip()
        if boxed_match
        else response.strip().split("\n")[-1]
    )

    return {
        "problem": problem["problem"],
        "ground_truth": problem["answer"],
        "predicted": predicted,
        "correct": check_science_answer(predicted, problem["answer"]),
        "topic": problem.get("topic", "unknown"),
        "domain": problem.get("domain", "unknown"),
        "raw_response": response[:300] + "...",
    }


def evaluate_science(
    model_path: str,
    tasks: list[str] | None = None,
    max_samples: int | None = None,
    output_dir: str = "eval_results/science",
) -> dict[str, Any]:
    """
    评估科学任务。

    Args:
        model_path: 模型 checkpoint 路径
        tasks: 要评估的任务列表 (physics, chemistry, symbolic_math, science_agent)
        max_samples: 每任务最大样本数
        output_dir: 输出目录

    Returns:
        dict: 包含 per_domain 和 overall 的准确率
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    os.makedirs(output_dir, exist_ok=True)

    if tasks is None:
        tasks = list(SCIENCE_EVAL_TASKS.keys())

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.cuda()

    domain_results = {}
    all_correct = 0
    all_total = 0

    for task_name in tasks:
        if task_name not in SCIENCE_EVAL_TASKS:
            print(f"Unknown task: {task_name}, skipping")
            continue

        problems = SCIENCE_EVAL_TASKS[task_name]
        if max_samples:
            problems = problems[:max_samples]

        print(f"\nEvaluating {task_name} ({len(problems)} problems)...")

        results = []
        correct = 0

        for i, prob in enumerate(problems):
            result = evaluate_single_problem(
                prob, model, tokenizer, device
            )
            if result["correct"]:
                correct += 1
            results.append(result)

        accuracy = correct / len(problems) if problems else 0
        domain_results[task_name] = {
            "total": len(problems),
            "correct": correct,
            "accuracy": accuracy,
            "results": results,
        }

        all_correct += correct
        all_total += len(problems)

        print(f"  {task_name}: {correct}/{len(problems)} = {accuracy:.4f}")

    overall_accuracy = all_correct / all_total if all_total else 0

    # 保存结果
    output_path = os.path.join(output_dir, "science_results.json")
    report = {
        "model_path": model_path,
        "overall": {
            "total": all_total,
            "correct": all_correct,
            "accuracy": overall_accuracy,
        },
        "per_domain": {
            k: {
                "total": v["total"],
                "correct": v["correct"],
                "accuracy": v["accuracy"],
            }
            for k, v in domain_results.items()
        },
        "detailed_results": {
            k: v["results"] for k, v in domain_results.items()
        },
    }
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"  Overall Accuracy: {overall_accuracy:.4f}")
    print(f"  Total: {all_correct}/{all_total}")
    print(f"{'='*50}")
    for task_name, dr in domain_results.items():
        acc = dr["accuracy"]
        total = dr["total"]
        correct = dr["correct"]
        print(f"  {task_name:20s}: {acc:.4f} ({correct}/{total})")
    print(f"{'='*50}")
    print(f"Results saved to {output_path}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate science domain tasks"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model checkpoint.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=None,
        choices=["physics", "chemistry", "symbolic_math", "science_agent"],
        help="Science tasks to evaluate.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Max samples per task.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="eval_results/science",
    )
    args = parser.parse_args()

    evaluate_science(
        model_path=args.model_path,
        tasks=args.tasks,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
