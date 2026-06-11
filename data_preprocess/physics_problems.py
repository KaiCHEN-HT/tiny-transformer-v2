"""
物理问题数据集预处理脚本。

将物理/科学问题数据集转换为 verl 标准的 Parquet 格式。

支持的原始格式:
- JSONL: {"question": "...", "answer": "...", "explanation": "...", "topic": "..."}
- HuggingFace datasets

输出 Parquet schema:
- data_source: str      如 "physics_mechanics", "physics_thermo" 等
- prompt: str           chat_template 格式
- ability: str          如 "physics_reasoning"
- reward_model: dict    {"ground_truth": str}
- extra_info: dict      包含 topic, num_steps 等
"""

import argparse
import os

import datasets

try:
    from .utils import build_sample_dataset, load_jsonl
except ImportError:
    from utils import build_sample_dataset, load_jsonl


TOPIC_MAP = {
    "mechanics": "physics_mechanics",
    "thermodynamics": "physics_thermo",
    "electromagnetism": "physics_electro",
    "optics": "physics_optics",
    "quantum": "physics_quantum",
    "relativity": "physics_relativity",
    "fluid": "physics_fluid",
    "waves": "physics_waves",
}


def make_map_fn(split: str):
    """构建数据映射函数。"""

    def map_fn(example: dict, idx: int) -> dict:
        question = example.get("question", "")
        answer = example.get("answer", "")
        explanation = example.get("explanation", "")
        topic = example.get("topic", "general")

        data_source = TOPIC_MAP.get(topic.lower(), "physics_general")

        prompt = (
            f"<|im_start|>user\n{question}\n"
            f"Please solve this step by step, showing all calculations "
            f"and derivations.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        return {
            "data_source": data_source,
            "prompt": prompt,
            "ability": "physics_reasoning",
            "reward_model": {
                "ground_truth": answer,
            },
            "extra_info": {
                "idx": idx,
                "split": split,
                "topic": topic,
                "explanation": explanation,
            },
        }

    return map_fn


def make_map_fn_chemistry(split: str):
    """化学数据映射函数。"""
    base_fn = make_map_fn(split)

    def map_fn(example: dict, idx: int) -> dict:
        result = base_fn(example, idx)
        result["data_source"] = "chemistry_general"
        result["ability"] = "chemistry_reasoning"
        return result

    return map_fn


def preprocess_physics_problems(
    input_path: str | None = None,
    input_format: str = "jsonl",
    local_dir: str = "./data/physics",
    train_split: float = 0.9,
    include_chemistry: bool = False,
) -> None:
    """
    主预处理函数。
    """
    os.makedirs(local_dir, exist_ok=True)

    if input_path is None:
        sample_data = {
            "question": [
                "A ball of mass 2 kg is thrown upward with initial velocity 15 m/s. Neglecting air resistance, what is the maximum height reached? (g = 9.8 m/s^2)",
                "A 5 kg block slides down a frictionless incline of 30 degrees. Find its acceleration.",
                "Calculate the electric field at a distance of 0.5 m from a point charge of 2 microcoulombs. (k = 8.99 x 10^9 N·m^2/C^2)",
                "A gas expands isothermally at 300 K from 2 L to 5 L. If the initial pressure is 1 atm, find the work done.",
                "Two waves y1 = 5 sin(2t) and y2 = 5 sin(2t + pi/3) interfere. Find the amplitude of the resultant wave.",
                "A photon has wavelength 500 nm. Calculate its energy in eV. (h = 6.626 x 10^-34 J·s, c = 3 x 10^8 m/s)",
                "Calculate the gravitational force between Earth (5.97e24 kg) and Moon (7.34e22 kg), distance 3.84e8 m. (G = 6.67e-11 N·m^2/kg^2)",
                "A circuit has a 12V battery and resistors R1=4Ω, R2=6Ω in parallel. Find the total current.",
            ],
            "answer": [
                "11.48 m",
                "4.9 m/s^2",
                "7.19 x 10^4 N/C directed radially outward",
                "2.31 L·atm (approximately 234 J)",
                "8.66 units",
                "2.48 eV",
                "1.98 x 10^20 N",
                "5 A",
            ],
            "explanation": [
                "Use v^2 = u^2 - 2gh with v=0 at max height.",
                "a = g sin(theta) = 9.8 * 0.5 = 4.9 m/s^2",
                "E = kQ/r^2 = (8.99e9)(2e-6)/(0.5)^2",
                "W = nRT ln(V2/V1) = P1V1 ln(V2/V1)",
                "Resultant amplitude = sqrt(A1^2 + A2^2 + 2A1A2 cos(phi))",
                "E = hc/lambda = (6.626e-34)(3e8)/(500e-9) = 3.97e-19 J = 2.48 eV",
                "F = GMm/r^2 = (6.67e-11)(5.97e24)(7.34e22)/(3.84e8)^2",
                "R_eq = (4*6)/(4+6) = 2.4Ω, I = V/R = 12/2.4 = 5A",
            ],
            "topic": [
                "mechanics",
                "mechanics",
                "electromagnetism",
                "thermodynamics",
                "waves",
                "quantum",
                "mechanics",
                "electromagnetism",
            ],
        }
        dataset = build_sample_dataset(sample_data)
    elif input_format == "jsonl":
        dataset = load_jsonl(input_path)
    elif input_format == "hf":
        dataset = datasets.load_dataset(input_path, split="train")
    else:
        raise ValueError(f"Unknown input_format: {input_format}")

    map_fn = make_map_fn_chemistry("train") if include_chemistry else make_map_fn("train")

    train_dataset = dataset.map(function=map_fn, with_indices=True)
    train_dataset = train_dataset.select(
        range(int(len(train_dataset) * train_split))
    )

    test_map_fn = (
        make_map_fn_chemistry("test") if include_chemistry else make_map_fn("test")
    )
    test_dataset = dataset.map(function=test_map_fn, with_indices=True)
    test_dataset = test_dataset.select(
        range(int(len(test_dataset) * train_split), len(test_dataset))
    )

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
    print(
        f"Physics dataset saved: "
        f"train={len(train_dataset)}, test={len(test_dataset)} "
        f"-> {local_dir}/{{train,test}}.parquet"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess physics problem datasets for verl RL training"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=None,
        help="Input data file (JSONL or HF dataset name).",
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
        default="./data/physics",
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--include_chemistry",
        action="store_true",
        help="Use chemistry mapping instead of physics.",
    )
    args = parser.parse_args()

    preprocess_physics_problems(
        input_path=args.input_path,
        input_format=args.input_format,
        local_dir=args.local_dir,
        train_split=args.train_split,
        include_chemistry=args.include_chemistry,
    )
