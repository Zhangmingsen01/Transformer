"""
功能概述：
本文件提供 Transformer 机器翻译项目的通用工具函数，包括随机种子设置、设备选择、
日志与 JSON 保存、时长统计、训练曲线绘制以及中文展示格式处理。

输入输出说明：
- 输入：训练、评测和可视化阶段传入的路径、参数、文本与指标字典。
- 输出：日志器、JSON 文件、绘图结果、可读文本以及辅助统计信息。
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """统一设置 Python、NumPy 和 PyTorch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preference: str) -> torch.device:
    """根据用户偏好与环境能力解析实际使用的设备。"""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(preference)


def configure_logger(output_dir: str | Path, logger_name: str = "transformer_mt") -> logging.Logger:
    """创建同时输出到终端和文件的日志器。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(output_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def save_json(path: str | Path, payload: dict[str, Any] | list[Any]) -> None:
    """把 Python 对象以 UTF-8 JSON 形式写入磁盘。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    """读取 JSON 文件。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """保存 PyTorch checkpoint。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def serialize_args(args: argparse.Namespace) -> dict[str, Any]:
    """把 argparse 命令行参数转换成可 JSON 序列化的普通字典。"""
    serialized: dict[str, Any] = {}
    for key, value in vars(args).items():
        serialized[key] = str(value) if isinstance(value, Path) else value
    return serialized


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型中可训练参数总量。"""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def format_seconds(seconds: float) -> str:
    """把秒数格式化为更易读的时长字符串。"""
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def maybe_detokenize_for_display(text: str) -> str:
    """若文本中含有中文字符，则去掉空格以便报告展示时更自然。"""
    if any(is_cjk(character) for character in text):
        return text.replace(" ", "")
    return text


def is_cjk(character: str) -> bool:
    """判断单个字符是否属于常见中日韩统一表意文字区间。"""
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
    )


def save_lines(path: str | Path, lines: list[str]) -> None:
    """按行写入 UTF-8 文本文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{line}\n")


def read_lines(path: str | Path) -> list[str]:
    """读取 UTF-8 文本文件并去除末尾换行。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def plot_training_curves(metrics: dict[str, Any], output_dir: str | Path) -> list[str]:
    """
    根据训练指标绘制 loss 与 BLEU 曲线。

    返回值是生成图片的文件名列表，便于上层记录到 JSON 中。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = metrics.get("history", [])
    if not history:
        return []

    import matplotlib.pyplot as plt

    epochs = [item["epoch"] for item in history]
    generated_files: list[str] = []

    loss_path = output_dir / "loss_curves.png"
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [item["train_loss"] for item in history], label="train_loss")
    plt.plot(epochs, [item["dev_loss"] for item in history], label="dev_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Dev Loss")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_path, dpi=160)
    plt.close()
    generated_files.append(loss_path.name)

    bleu_path = output_dir / "bleu_curves.png"
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [item["dev_bleu"] for item in history], label="dev_bleu")
    plt.xlabel("Epoch")
    plt.ylabel("BLEU")
    plt.title("Dev BLEU by Epoch")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(bleu_path, dpi=160)
    plt.close()
    generated_files.append(bleu_path.name)
    return generated_files


def start_timer() -> float:
    """返回当前时间戳，便于后续做耗时统计。"""
    return time.perf_counter()


def elapsed_seconds(start_time: float) -> float:
    """计算从开始时间到当前时刻的耗时。"""
    return time.perf_counter() - start_time
