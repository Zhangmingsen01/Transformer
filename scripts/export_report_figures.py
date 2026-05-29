"""
功能概述：
本脚本根据双方向训练输出目录，生成可直接插入实验报告的 6 张固定图。

输入输出说明：
- 输入：`metrics.json`、`eval_metrics.json`、`sample_translations.json`
- 输出：
  - `fig1_transformer_architecture.(png|svg)`
  - `fig2_data_pipeline.(png|svg)`
  - `fig3_zh2en_loss_curve.png`
  - `fig4_zh2en_bleu_curve.png`
  - `fig5_bidirectional_bleu_comparison.png`
  - `fig6_translation_cases.png`
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import maybe_detokenize_for_display


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export report-ready figures from Transformer run outputs.")
    parser.add_argument("--zh-run", type=Path, required=True, help="Run directory for zh2en formal training.")
    parser.add_argument("--en-run", type=Path, required=True, help="Run directory for en2zh formal training.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory used to store generated figures.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_run_assets(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    metrics = load_json(run_dir / "metrics.json")
    eval_metrics = load_json(run_dir / "eval_metrics.json")
    samples = load_json(run_dir / "sample_translations.json")
    return metrics, eval_metrics, samples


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


def save_figure(fig, output_dir: Path, stem: str, export_svg: bool = False) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    if export_svg:
        fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")


def draw_box(ax, x: float, y: float, w: float, h: float, text: str, facecolor: str, edgecolor: str = "#4b5563") -> None:
    from matplotlib.patches import FancyBboxPatch

    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.4,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=10)


def draw_arrow(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#334155"},
    )


def export_architecture_figure(output_dir: Path) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.03, 0.33, 0.13, 0.22, "Source Tokens\n+\nPositional Encoding", "#dbeafe")
    draw_box(ax, 0.22, 0.2, 0.18, 0.5, "4 x Encoder Layer\nSelf-Attention\n+\nFeed Forward", "#dcfce7")
    draw_box(ax, 0.47, 0.33, 0.13, 0.22, "Target Prefix\n+\nPositional Encoding", "#fef3c7")
    draw_box(ax, 0.66, 0.2, 0.18, 0.5, "4 x Decoder Layer\nMasked Self-Attn\n+\nCross-Attn\n+\nFeed Forward", "#fde68a")
    draw_box(ax, 0.88, 0.33, 0.09, 0.22, "Linear\n+\nSoftmax", "#fecaca")

    draw_arrow(ax, 0.16, 0.44, 0.22, 0.44)
    draw_arrow(ax, 0.40, 0.44, 0.47, 0.44)
    draw_arrow(ax, 0.60, 0.44, 0.66, 0.44)
    draw_arrow(ax, 0.84, 0.44, 0.88, 0.44)
    draw_arrow(ax, 0.40, 0.58, 0.66, 0.58)
    ax.text(0.53, 0.62, "Encoder Memory", ha="center", va="bottom", fontsize=10, color="#1e3a8a")
    ax.set_title("Transformer Encoder-Decoder Architecture Used in This Experiment")
    save_figure(fig, output_dir, "fig1_transformer_architecture", export_svg=True)
    plt.close(fig)


def export_pipeline_figure(output_dir: Path) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    blocks = [
        (0.03, 0.3, 0.14, 0.3, "NiuTrans\nsample-data", "#dbeafe"),
        (0.22, 0.3, 0.18, 0.3, "prepare_data.py\nformal profile", "#dcfce7"),
        (0.45, 0.3, 0.16, 0.3, "processed\nzh2en / en2zh", "#fef3c7"),
        (0.66, 0.3, 0.14, 0.3, "train.py\nnode12", "#fde68a"),
        (0.84, 0.2, 0.13, 0.5, "best.pt\nmetrics.json\neval_metrics.json\nsample_translations.json", "#fecaca"),
    ]
    for x, y, w, h, text, color in blocks:
        draw_box(ax, x, y, w, h, text, color)

    for start_x, end_x in ((0.17, 0.22), (0.40, 0.45), (0.61, 0.66), (0.80, 0.84)):
        draw_arrow(ax, start_x, 0.45, end_x, 0.45)

    ax.set_title("Formal Experiment Data and Training Pipeline on node12")
    save_figure(fig, output_dir, "fig2_data_pipeline", export_svg=True)
    plt.close(fig)


def export_loss_curve(output_dir: Path, zh_metrics: dict[str, Any]) -> None:
    plt = configure_matplotlib()
    history = zh_metrics["history"]
    epochs = [item["epoch"] for item in history]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(epochs, [item["train_loss"] for item in history], marker="o", linewidth=2, label="train_loss")
    ax.plot(epochs, [item["dev_loss"] for item in history], marker="s", linewidth=2, label="dev_loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("zh2en Training and Validation Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    save_figure(fig, output_dir, "fig3_zh2en_loss_curve")
    plt.close(fig)


def export_bleu_curve(output_dir: Path, zh_metrics: dict[str, Any]) -> None:
    plt = configure_matplotlib()
    history = zh_metrics["history"]
    epochs = [item["epoch"] for item in history]
    bleu_values = [item["dev_bleu"] for item in history]
    best_epoch = int(zh_metrics.get("best_epoch", epochs[bleu_values.index(max(bleu_values))]))
    best_bleu = float(zh_metrics.get("best_dev_bleu", max(bleu_values)))

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(epochs, bleu_values, marker="o", linewidth=2.2, color="#2563eb", label="dev_bleu")
    ax.scatter([best_epoch], [best_bleu], color="#dc2626", zorder=3, label=f"best epoch = {best_epoch}")
    ax.annotate(
        f"{best_bleu:.2f}",
        xy=(best_epoch, best_bleu),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=10,
        color="#991b1b",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BLEU")
    ax.set_title("zh2en Validation BLEU by Epoch")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    save_figure(fig, output_dir, "fig4_zh2en_bleu_curve")
    plt.close(fig)


def export_bleu_comparison(output_dir: Path, zh_eval: dict[str, Any], en_eval: dict[str, Any]) -> None:
    plt = configure_matplotlib()
    labels = ["zh2en-dev", "zh2en-test", "en2zh-dev", "en2zh-test"]
    values = [
        float(zh_eval["dev"]["bleu"]),
        float(zh_eval["test"]["bleu"]),
        float(en_eval["dev"]["bleu"]),
        float(en_eval["test"]["bleu"]),
    ]
    colors = ["#2563eb", "#1d4ed8", "#f59e0b", "#d97706"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.set_ylabel("BLEU")
    ax.set_title("Bidirectional BLEU Comparison")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.2, f"{value:.1f}", ha="center", va="bottom", fontsize=10)
    save_figure(fig, output_dir, "fig5_bidirectional_bleu_comparison")
    plt.close(fig)


def wrap_cell_text(text: str, width: int) -> str:
    normalized = maybe_detokenize_for_display(text)
    if not normalized:
        return ""
    return "\n".join(textwrap.wrap(normalized, width=width, break_long_words=True, replace_whitespace=False))


def pick_sample(samples: list[dict[str, Any]], sample_id: str) -> dict[str, Any]:
    for sample in samples:
        if str(sample.get("id")) == sample_id:
            return sample
    raise KeyError(f"Sample id `{sample_id}` not found in sample_translations.json")


def export_translation_cases(output_dir: Path, zh_samples: list[dict[str, Any]], en_samples: list[dict[str, Any]]) -> None:
    plt = configure_matplotlib()
    selected_rows = [
        ("zh2en", pick_sample(zh_samples, "test-000000")),
        ("zh2en", pick_sample(zh_samples, "test-000004")),
        ("en2zh", pick_sample(en_samples, "test-000001")),
        ("en2zh", pick_sample(en_samples, "test-000008")),
    ]

    col_labels = ["Direction", "Sample ID", "Source", "Reference", "Prediction"]
    cell_text: list[list[str]] = []
    for direction, sample in selected_rows:
        cell_text.append(
            [
                direction,
                str(sample["id"]),
                wrap_cell_text(str(sample["src_display"]), width=26),
                wrap_cell_text(str(sample["reference_display"]), width=34),
                wrap_cell_text(str(sample["prediction_display"]), width=34),
            ]
        )

    fig_height = 2.4 + sum(max(cell.count("\n") + 1 for cell in row[2:]) * 0.45 for row in cell_text)
    fig, ax = plt.subplots(figsize=(16, max(fig_height, 7.4)))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="left",
        loc="center",
        colColours=["#dbeafe", "#dbeafe", "#dcfce7", "#fef3c7", "#fee2e2"],
        colWidths=[0.08, 0.12, 0.23, 0.28, 0.29],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#94a3b8")
        if row == 0:
            cell.set_text_props(weight="bold", ha="center")
            cell.set_height(cell.get_height() * 1.15)
        elif col in {0, 1}:
            cell.set_text_props(ha="center", va="center")

    ax.set_title("Selected Translation Cases for the Final Report", fontsize=13, pad=16)
    save_figure(fig, output_dir, "fig6_translation_cases")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    zh_metrics, zh_eval, zh_samples = ensure_run_assets(args.zh_run)
    en_metrics, en_eval, en_samples = ensure_run_assets(args.en_run)
    _ = en_metrics

    export_architecture_figure(args.output_dir)
    export_pipeline_figure(args.output_dir)
    export_loss_curve(args.output_dir, zh_metrics)
    export_bleu_curve(args.output_dir, zh_metrics)
    export_bleu_comparison(args.output_dir, zh_eval, en_eval)
    export_translation_cases(args.output_dir, zh_samples, en_samples)

    print(f"Generated report figures under {args.output_dir}")


if __name__ == "__main__":
    main()
