"""
数学证明数据集预处理脚本。

将数学证明/推理数据集转换为 verl 标准的 Parquet 格式。

支持的原始格式:
- JSONL: 每行 {"question": "...", "answer": "...", "proof": "..."}
- HuggingFace datasets: 直接加载

输出 Parquet schema:
- data_source: str      数据集标识，用于匹配奖励函数
- prompt: str           chat_template 格式的 prompt
- ability: str          任务类别
- reward_model: dict    {"ground_truth": str}
- extra_info: dict      额外元数据
"""

import argparse
import os

import datasets
from verl.utils.hdfs_io import copy, makedirs

try:
    from .utils import build_sample_dataset, load_jsonl
except ImportError:
    from utils import build_sample_dataset, load_jsonl


def make_map_fn(split: str):
    """构建数据映射函数，将原始数据转换为 verl RLHF 格式。"""

    def map_fn(example: dict, idx: int) -> dict:
        question = example.get("question", "")
        answer = example.get("answer", "")
        proof = example.get("proof", "")

        # 构建 chat template 格式的 prompt
        prompt = (
            f"<|im_start|>user\n{question}\n"
            f"Please provide a step-by-step proof with detailed reasoning.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        return {
            "data_source": "math_proof",
            "prompt": prompt,
            "ability": "math_reasoning",
            "reward_model": {"ground_truth": answer},
            "extra_info": {
                "idx": idx,
                "split": split,
                "proof": proof,
            },
        }

    return map_fn


def make_map_fn_symbolic(split: str):
    """专门用于符号推理数据集的映射函数。"""
    # 复用通用逻辑，data_source 不同
    general_fn = make_map_fn(split)

    def map_fn(example: dict, idx: int) -> dict:
        result = general_fn(example, idx)
        result["data_source"] = "math_proof_symbolic"
        return result

    return map_fn



def preprocess_math_proof(
    input_path: str | None = None,
    input_format: str = "jsonl",
    local_dir: str = "./data/math_proof",
    train_split: float = 0.9,
) -> None:
    """
    主预处理函数。

    Args:
        input_path: 输入文件路径。None 则生成示例数据。
        input_format: jsonl 或 hf (HuggingFace dataset name)
        local_dir: 输出目录
        train_split: 训练集比例
    """
    os.makedirs(local_dir, exist_ok=True)

    if input_path is None:
        sample_data = {
            "question": [
                "Prove that sqrt(2) is irrational.",
                "Prove the Pythagorean theorem: a^2 + b^2 = c^2 for a right triangle.",
                "Prove that the sum of the first n odd numbers equals n^2.",
                "Prove that there are infinitely many prime numbers.",
                "Prove the binomial theorem: (x + y)^n = sum_{k=0}^n C(n,k) x^{n-k} y^k.",
                "Prove that e is irrational.",
                "Prove the Cauchy-Schwarz inequality.",
                "Prove that a continuous function on a closed interval is bounded.",
            ],
            "answer": [
                "Suppose sqrt(2) = p/q in lowest terms. Then p^2 = 2q^2, so p is even, p=2k. Then 4k^2 = 2q^2, so q^2 = 2k^2, so q is even. Contradiction.",
                "Construct squares on each side. The area of the square on the hypotenuse equals the sum of areas on the legs by rearranging triangles.",
                "The nth odd number is 2n-1. Sum = 1+3+...+(2n-1) = n(1+(2n-1))/2 = n^2. Alternatively, proof by induction.",
                "Suppose p_1,...,p_n are all primes. Consider N = p_1*...*p_n + 1. N is either prime (contradiction) or has a prime factor not in the list (contradiction).",
                "Base case n=0: (x+y)^0 = 1 = C(0,0)x^0y^0. Inductive step: multiply both sides by (x+y) and use Pascal's identity.",
                "Assume e = a/b in lowest terms. Write e = sum_{k=0}^b 1/k! + sum_{k=b+1}^inf 1/k!. Multiply by b!. The first sum is integer, the second is between 0 and 1. Contradiction.",
                "Define f(t) = ||u - tv||^2 >= 0. Expand: ||u||^2 - 2t(u·v) + t^2||v||^2 >= 0. Quadratic in t with discriminant <= 0 gives (u·v)^2 <= ||u||^2 ||v||^2.",
                "If f is continuous on [a,b], suppose it's unbounded. For each n, exists x_n with |f(x_n)| > n. Bolzano-Weierstrass gives convergent subsequence. Continuity gives contradiction.",
            ],
            "proof": [
                "Proof by contradiction using the fundamental theorem of arithmetic.",
                "Geometric proof using area decomposition.",
                "Arithmetic series formula and induction.",
                "Euclid's classic proof by contradiction.",
                "Induction on n using Pascal's identity.",
                "Fourier's proof using series expansion.",
                "Quadratic form and discriminant method.",
                "Bolzano-Weierstrass and continuity argument.",
            ],
        }
        dataset = build_sample_dataset(sample_data)
    elif input_format == "jsonl":
        dataset = load_jsonl(input_path)
    elif input_format == "hf":
        dataset = datasets.load_dataset(input_path, split="train")
    else:
        raise ValueError(f"Unknown input_format: {input_format}")

    # 应用映射
    train_dataset = dataset.map(
        function=make_map_fn("train"), with_indices=True
    )
    train_dataset = train_dataset.select(
        range(int(len(train_dataset) * train_split))
    )

    test_dataset = dataset.map(
        function=make_map_fn("test"), with_indices=True
    )
    test_dataset = test_dataset.select(
        range(int(len(test_dataset) * train_split), len(test_dataset))
    )

    # 保存 Parquet
    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
    print(
        f"Math proof dataset saved: "
        f"train={len(train_dataset)}, test={len(test_dataset)} "
        f"-> {local_dir}/{{train,test}}.parquet"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess math proof datasets for verl RL training"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=None,
        help="Path to input data file. Generates sample data if not provided.",
    )
    parser.add_argument(
        "--input_format",
        type=str,
        default="jsonl",
        choices=["jsonl", "hf"],
        help="Input data format.",
    )
    parser.add_argument(
        "--local_dir",
        type=str,
        default="./data/math_proof",
        help="Output directory for Parquet files.",
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.9,
        help="Fraction of data for training.",
    )
    args = parser.parse_args()

    preprocess_math_proof(
        input_path=args.input_path,
        input_format=args.input_format,
        local_dir=args.local_dir,
        train_split=args.train_split,
    )
