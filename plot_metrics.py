"""
功能概述：
本文件用于根据训练阶段保存的 `metrics.json` 重新绘制 loss 和 BLEU 曲线。

输入输出说明：
- 输入：训练输出目录下的 `metrics.json` 文件。
- 输出：输出目录中的 `loss_curves.png` 和 `bleu_curves.png`。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils import load_json, plot_training_curves


def parse_args() -> argparse.Namespace:
    """解析绘图脚本参数。"""
    parser = argparse.ArgumentParser(description="Plot loss and BLEU curves from metrics.json.")
    parser.add_argument("--metrics", type=Path, required=True, help="Path to metrics.json.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory used to store generated plots.")
    return parser.parse_args()


def main() -> None:
    """执行训练曲线绘制。"""
    args = parse_args()
    metrics = load_json(args.metrics)
    output_dir = args.output_dir or args.metrics.parent
    generated_files = plot_training_curves(metrics=metrics, output_dir=output_dir)
    print(f"Generated plots: {generated_files}")


if __name__ == "__main__":
    main()

