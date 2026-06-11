"""
数据预处理公共工具。

提供:
- load_jsonl: 统一的 JSONL 文件加载
- build_sample_dataset: 从字典构建示例 dataset
"""

import json

import datasets


def load_jsonl(file_path: str) -> datasets.Dataset:
    """从 JSONL 文件加载数据为 HuggingFace Dataset。

    Args:
        file_path: JSONL 文件路径，每行一个 JSON 对象

    Returns:
        datasets.Dataset
    """
    data = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return datasets.Dataset.from_list(data)


def build_sample_dataset(sample_data: dict[str, list]) -> datasets.Dataset:
    """从字典构建示例数据集。

    Args:
        sample_data: 键为列名、值为列表的字典

    Returns:
        datasets.Dataset
    """
    return datasets.Dataset.from_dict(sample_data)
