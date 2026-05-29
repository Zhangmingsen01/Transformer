"""
功能概述：
本脚本根据两组 en2zh 对比实验输出目录，生成可插入实验报告的对比图。

输入输出说明：
- 输入：两组 run 的 `metrics.json` 和可选的 `eval_metrics.json`
- 输出：
  - `fig10_en2zh_ablation_bleu_curve.png`
  - `fig11_en2zh_ablation_best_bleu_bar.png`
  - `fig12_en2zh_ablation_epoch_time_bar.png`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export en2zh ablation figures.")
    parser.add_argument("--small-run", type=Path, required=True, help="Smaller-capacity en2zh run directory.")
    parser.add_argument("--large-run", type=Path, required=True, help="Larger-capacity en2zh run directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory used to store generated figures.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "AR PL UMing CN",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def save_figure(fig, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")


def export_bleu_curve(output_dir: Path, small_metrics: dict[str, Any], large_metrics: dict[str, Any]) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))

    small_history = small_metrics.get("history", [])
    large_history = large_metrics.get("history", [])
    ax.plot(
        [item["epoch"] for item in small_history],
        [item["dev_bleu"] for item in small_history],
        marker="o",
        linewidth=2,
        label="small model",
        color="#2563eb",
    )
    ax.plot(
        [item["epoch"] for item in large_history],
        [item["dev_bleu"] for item in large_history],
        marker="s",
        linewidth=2,
        label="large model",
        color="#dc2626",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dev BLEU")
    ax.set_title("en2zh Ablation: Dev BLEU by Epoch")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    save_figure(fig, output_dir, "fig10_en2zh_ablation_bleu_curve")
    plt.close(fig)


def export_best_bleu_bar(output_dir: Path, small_metrics: dict[str, Any], large_metrics: dict[str, Any]) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.8, 5.2))

    labels = ["small model", "large model"]
    values = [float(small_metrics.get("best_dev_bleu", 0.0)), float(large_metrics.get("best_dev_bleu", 0.0))]
    bars = ax.bar(labels, values, color=["#2563eb", "#dc2626"], width=0.58)
    ax.set_ylabel("Best Dev BLEU")
    ax.set_title("en2zh Ablation: Best Dev BLEU Comparison")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.15, f"{value:.2f}", ha="center", va="bottom")
    save_figure(fig, output_dir, "fig11_en2zh_ablation_best_bleu_bar")
    plt.close(fig)


def export_epoch_time_bar(output_dir: Path, small_metrics: dict[str, Any], large_metrics: dict[str, Any]) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.8, 5.2))

    def average_epoch_seconds(metrics: dict[str, Any]) -> float:
        history = metrics.get("history", [])
        if not history:
            return 0.0
        return sum(float(item["epoch_seconds"]) for item in history) / len(history)

    labels = ["small model", "large model"]
    values = [average_epoch_seconds(small_metrics), average_epoch_seconds(large_metrics)]
    bars = ax.bar(labels, values, color=["#2563eb", "#dc2626"], width=0.58)
    ax.set_ylabel("Average Epoch Time (s)")
    ax.set_title("en2zh Ablation: Average Epoch Time")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + max(values) * 0.02, f"{value:.1f}", ha="center", va="bottom")
    save_figure(fig, output_dir, "fig12_en2zh_ablation_epoch_time_bar")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    small_metrics = load_json(args.small_run / "metrics.json")
    large_metrics = load_json(args.large_run / "metrics.json")

    export_bleu_curve(args.output_dir, small_metrics, large_metrics)
    export_best_bleu_bar(args.output_dir, small_metrics, large_metrics)
    export_epoch_time_bar(args.output_dir, small_metrics, large_metrics)
    print(f"Generated en2zh ablation figures under {args.output_dir}")


if __name__ == "__main__":
    main()
