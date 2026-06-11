"""
科学智能体多轮交互数据预处理脚本。

处理包含工具调用轨迹的科学智能体交互数据，用于多轮 RL 训练。

数据格式:
- JSONL: {"messages": [{"role": "user", "content": "..."},
                        {"role": "assistant", "content": "...", "tool_calls": [...]},
                        {"role": "tool", "content": "..."}],
           "ground_truth": "...",
           "tools_required": [...]}

输出 Parquet schema:
- data_source: str
- prompt: str          完整的对话历史作为 prompt
- ability: str
- reward_model: dict
- extra_info: dict     包含 tools_required, num_turns 等
"""

import argparse
import os

import datasets

try:
    from .utils import build_sample_dataset, load_jsonl
except ImportError:
    from utils import build_sample_dataset, load_jsonl


def make_map_fn(split: str):
    """构建多轮科学智能体数据映射函数。"""

    def map_fn(example: dict, idx: int) -> dict:
        messages = example.get("messages", [])
        ground_truth = example.get("ground_truth", "")
        tools_required = example.get("tools_required", [])
        domain = example.get("domain", "general_science")

        # 使用 messages 构建 prompt（保留工具调用历史）
        if messages:
            prompt_parts = []
            for msg in messages[:-1]:  # 除最后一条 assistant 消息外
                role = msg.get("role", "user")
                content = msg.get("content", "")

                if role == "tool":
                    prompt_parts.append(
                        f"<|im_start|>tool\n{content}<|im_end|>\n"
                    )
                elif role == "user":
                    prompt_parts.append(
                        f"<|im_start|>user\n{content}<|im_end|>\n"
                    )
                elif role == "assistant":
                    tool_calls = msg.get("tool_calls", [])
                    if tool_calls:
                        prompt_parts.append(
                            f"<|im_start|>assistant\n"
                            f"{content}\n"
                            f"<tool_call>{__import__('json').dumps(tool_calls)}</tool_call>"
                            f"<|im_end|>\n"
                        )
                    else:
                        prompt_parts.append(
                            f"<|im_start|>assistant\n{content}<|im_end|>\n"
                        )

            # 最后一条 assistant 消息作为生成目标的前缀
            last_msg = messages[-1]
            if last_msg.get("role") == "assistant":
                prompt_parts.append(
                    f"<|im_start|>assistant\n"
                )
            else:
                prompt_parts.append(
                    f"<|im_start|>assistant\n"
                )

            prompt = "".join(prompt_parts)
        else:
            # 无 messages 时的 fallback
            question = example.get("question", "")
            prompt = (
                f"<|im_start|>user\n{question}\n"
                f"Please solve this step by step, using available tools when needed."
                f"<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

        return {
            "data_source": f"science_agent_{domain}",
            "prompt": prompt,
            "ability": "science_agent",
            "reward_model": {"ground_truth": ground_truth},
            "extra_info": {
                "idx": idx,
                "split": split,
                "domain": domain,
                "tools_required": tools_required,
                "num_turns": len(messages),
            },
        }

    return map_fn


def preprocess_science_agent_data(
    input_path: str | None = None,
    input_format: str = "jsonl",
    local_dir: str = "./data/science_agent",
    train_split: float = 0.9,
) -> None:
    """主预处理函数。"""
    os.makedirs(local_dir, exist_ok=True)

    if input_path is None:
        sample_data = {
            "question": [
                "Solve the integral of x^2 * sin(x) dx using symbolic computation.",
                "Derive the formula for escape velocity from a planet of mass M and radius R.",
                "Find the equilibrium constant K for the reaction 2NO2 <=> N2O4 at 298K given ΔG° = -4.73 kJ/mol.",
                "Calculate the eigenvalues of the matrix [[1,2],[3,4]] and verify with symbolic computation.",
            ],
            "ground_truth": [
                "-x^2*cos(x) + 2*x*sin(x) + 2*cos(x) + C",
                "v_escape = sqrt(2GM/R)",
                "K = 6.75",
                "eigenvalues: (5 ± sqrt(33))/2",
            ],
            "domain": [
                "mathematics",
                "physics",
                "chemistry",
                "mathematics",
            ],
            "tools_required": [
                ["sympy_calc"],
                ["sympy_calc", "unit_converter"],
                ["sympy_calc"],
                ["sympy_calc"],
            ],
            "messages": [
                [
                    {"role": "user", "content": "Solve the integral of x^2 * sin(x) dx."},
                    {"role": "assistant", "content": "I'll use sympy to compute this integral step by step."},
                    {"role": "tool", "content": "integrate(x^2*sin(x), x) = -x^2*cos(x) + 2*x*sin(x) + 2*cos(x) + C"},
                ],
                [
                    {"role": "user", "content": "Derive escape velocity formula."},
                    {"role": "assistant", "content": "Starting from energy conservation: KE + PE = 0 at infinity."},
                ],
                [
                    {"role": "user", "content": "Find K for 2NO2 <=> N2O4 at 298K, ΔG° = -4.73 kJ/mol."},
                    {"role": "assistant", "content": "Using ΔG° = -RT ln(K)."},
                    {"role": "tool", "content": "ln(K) = 4730/(8.314*298) = 1.909, K = e^1.909 = 6.75"},
                ],
                [
                    {"role": "user", "content": "Eigenvalues of [[1,2],[3,4]]."},
                    {"role": "assistant", "content": "Characteristic equation: det([[1-λ,2],[3,4-λ]]) = 0."},
                    {"role": "tool", "content": "λ^2 - 5λ - 2 = 0, λ = (5 ± sqrt(33))/2"},
                ],
            ],
        }
        dataset = build_sample_dataset(sample_data)
    elif input_format == "jsonl":
        dataset = load_jsonl(input_path)
    elif input_format == "hf":
        dataset = datasets.load_dataset(input_path, split="train")
    else:
        raise ValueError(f"Unknown input_format: {input_format}")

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

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
    print(
        f"Science agent dataset saved: "
        f"train={len(train_dataset)}, test={len(test_dataset)} "
        f"-> {local_dir}/{{train,test}}.parquet"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess science agent interaction data for verl RL training"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--input_format",
        type=str,
        default="jsonl",
        choices=["jsonl", "hf"],
    )
    parser.add_argument(
        "--local_dir",
        type=str,
        default="./data/science_agent",
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.9,
    )
    args = parser.parse_args()

    preprocess_science_agent_data(
        input_path=args.input_path,
        input_format=args.input_format,
        local_dir=args.local_dir,
        train_split=args.train_split,
    )
