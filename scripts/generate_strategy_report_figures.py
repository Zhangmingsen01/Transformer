"""
Generate report-ready strategy comparison figures for the node13 experiments.

Inputs:
- Three zh2en run directories and three en2zh run directories via repeated CLI args.
- Each run spec uses the format `label=/abs/or/relative/path`.

Outputs under the requested output directory:
- fig1_zh2en_strategy_dev_bleu_curve.png
- fig2_zh2en_strategy_test_bleu_bar.png
- fig3_zh2en_strategy_epoch_time_bar.png
- fig4_en2zh_strategy_dev_bleu_curve.png
- fig5_en2zh_strategy_test_bleu_bar.png
- fig6_en2zh_strategy_epoch_time_bar.png
- strategy_summary.csv
- strategy_case_examples.json
- strategy_case_examples.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import maybe_detokenize_for_display


EXPECTED_STRATEGY_ORDER = ("baseline", "no_ls", "warmup2000")
DISPLAY_LABELS = {
    "baseline": "baseline",
    "no_ls": "no-LS",
    "warmup2000": "warmup=2000",
}
PALETTE = {
    "baseline": "#2563eb",
    "no_ls": "#dc2626",
    "warmup2000": "#16a34a",
}


@dataclass
class RunBundle:
    direction: str
    strategy_key: str
    display_label: str
    run_dir: Path
    metrics: dict[str, Any]
    eval_metrics: dict[str, Any]
    samples: list[dict[str, Any]]

    @property
    def best_epoch(self) -> int:
        return int(self.metrics.get("best_epoch", 0))

    @property
    def best_dev_bleu(self) -> float:
        return float(self.metrics.get("best_dev_bleu", 0.0))

    @property
    def test_bleu(self) -> float:
        return float(self.eval_metrics.get("test", {}).get("bleu", 0.0))

    @property
    def batch_size(self) -> int:
        return int(self.metrics.get("args", {}).get("batch_size", 0))

    @property
    def warmup_steps(self) -> int:
        return int(self.metrics.get("args", {}).get("warmup_steps", 0))

    @property
    def label_smoothing(self) -> float:
        return float(self.metrics.get("args", {}).get("label_smoothing", 0.0))

    @property
    def total_time_seconds(self) -> float:
        return float(self.metrics.get("elapsed_seconds", 0.0))

    @property
    def avg_epoch_seconds(self) -> float:
        history = self.metrics.get("history", [])
        if not history:
            return 0.0
        return sum(float(item["epoch_seconds"]) for item in history) / len(history)

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self.metrics.get("history", []))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate node13 strategy figures and summary files.")
    parser.add_argument(
        "--zh-run",
        action="append",
        default=[],
        help="zh2en run spec in the format strategy_key=run_dir.",
    )
    parser.add_argument(
        "--en-run",
        action="append",
        default=[],
        help="en2zh run spec in the format strategy_key=run_dir.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory used to store generated assets.")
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


def normalize_strategy_key(raw_key: str) -> str:
    key = raw_key.strip().lower().replace("-", "_")
    aliases = {
        "base": "baseline",
        "baseline": "baseline",
        "no_ls": "no_ls",
        "nols": "no_ls",
        "warmup2000": "warmup2000",
        "warmup_2000": "warmup2000",
        "warmup": "warmup2000",
    }
    if key not in aliases:
        raise ValueError(f"Unsupported strategy key `{raw_key}`.")
    return aliases[key]


def parse_run_specs(specs: list[str], direction: str) -> list[RunBundle]:
    bundles: list[RunBundle] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Run spec `{spec}` must use the format strategy_key=run_dir.")
        raw_key, raw_path = spec.split("=", 1)
        strategy_key = normalize_strategy_key(raw_key)
        run_dir = Path(raw_path).expanduser().resolve()
        metrics_path = run_dir / "metrics.json"
        eval_path = run_dir / "eval_metrics.json"
        samples_path = run_dir / "sample_translations.json"
        for required_path in (metrics_path, eval_path, samples_path):
            if not required_path.exists():
                raise FileNotFoundError(f"Missing required artifact: {required_path}")

        metrics = load_json(metrics_path)
        eval_metrics = load_json(eval_path)
        samples = load_json(samples_path)

        actual_direction = str(metrics.get("direction", ""))
        if actual_direction != direction:
            raise ValueError(f"Run `{run_dir}` has direction `{actual_direction}`, expected `{direction}`.")

        if not metrics.get("history"):
            raise ValueError(f"Run `{run_dir}` has empty training history.")

        bundles.append(
            RunBundle(
                direction=direction,
                strategy_key=strategy_key,
                display_label=DISPLAY_LABELS[strategy_key],
                run_dir=run_dir,
                metrics=metrics,
                eval_metrics=eval_metrics,
                samples=samples,
            )
        )

    seen = {bundle.strategy_key for bundle in bundles}
    expected = set(EXPECTED_STRATEGY_ORDER)
    if seen != expected:
        raise ValueError(f"{direction} run specs must cover {EXPECTED_STRATEGY_ORDER}, got {sorted(seen)}.")
    ordered = sorted(bundles, key=lambda item: EXPECTED_STRATEGY_ORDER.index(item.strategy_key))
    return ordered


def export_dev_bleu_curve(output_dir: Path, bundles: list[RunBundle], stem: str, title: str) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))

    for bundle in bundles:
        epochs = [item["epoch"] for item in bundle.history]
        values = [item["dev_bleu"] for item in bundle.history]
        ax.plot(
            epochs,
            values,
            marker="o",
            linewidth=2.1,
            label=bundle.display_label,
            color=PALETTE[bundle.strategy_key],
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dev BLEU")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    save_figure(fig, output_dir, stem)
    plt.close(fig)


def annotate_bars(ax, bars, values: list[float]) -> None:
    upper = max(values) if values else 0.0
    offset = max(upper * 0.02, 0.05)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + offset,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )


def export_metric_bar(
    output_dir: Path,
    bundles: list[RunBundle],
    stem: str,
    title: str,
    ylabel: str,
    value_getter,
) -> None:
    plt = configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    labels = [bundle.display_label for bundle in bundles]
    values = [float(value_getter(bundle)) for bundle in bundles]
    colors = [PALETTE[bundle.strategy_key] for bundle in bundles]
    bars = ax.bar(labels, values, color=colors, width=0.6)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    annotate_bars(ax, bars, values)
    save_figure(fig, output_dir, stem)
    plt.close(fig)


def export_summary_csv(output_dir: Path, all_bundles: list[RunBundle]) -> Path:
    output_path = output_dir / "strategy_summary.csv"
    fieldnames = [
        "direction",
        "strategy",
        "best_epoch",
        "best_dev_bleu",
        "test_bleu",
        "avg_epoch_seconds",
        "total_time_seconds",
        "batch_size",
        "warmup_steps",
        "label_smoothing",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for bundle in all_bundles:
            writer.writerow(
                {
                    "direction": bundle.direction,
                    "strategy": bundle.strategy_key,
                    "best_epoch": bundle.best_epoch,
                    "best_dev_bleu": f"{bundle.best_dev_bleu:.6f}",
                    "test_bleu": f"{bundle.test_bleu:.6f}",
                    "avg_epoch_seconds": f"{bundle.avg_epoch_seconds:.6f}",
                    "total_time_seconds": f"{bundle.total_time_seconds:.6f}",
                    "batch_size": bundle.batch_size,
                    "warmup_steps": bundle.warmup_steps,
                    "label_smoothing": f"{bundle.label_smoothing:.6f}",
                }
            )
    return output_path


def compute_similarity(reference_text: str, prediction_text: str) -> float:
    return SequenceMatcher(
        None,
        maybe_detokenize_for_display(reference_text),
        maybe_detokenize_for_display(prediction_text),
    ).ratio()


def compute_repetition_score(prediction_text: str) -> float:
    raw = prediction_text.strip()
    if not raw:
        return 0.0
    tokens = raw.split() if " " in raw else list(raw)
    tokens = [token for token in tokens if token]
    if len(tokens) < 2:
        return 0.0

    bigrams = [tuple(tokens[index : index + 2]) for index in range(len(tokens) - 1)]
    unique_bigrams = len(set(bigrams))
    repeated_bigram_ratio = 1.0 - (unique_bigrams / max(len(bigrams), 1))

    token_counts: dict[str, int] = {}
    for token in tokens:
        token_counts[token] = token_counts.get(token, 0) + 1
    repeated_token_ratio = (max(token_counts.values()) - 1) / len(tokens)
    return repeated_bigram_ratio * 0.7 + repeated_token_ratio * 0.3


def select_case_examples(bundle: RunBundle) -> list[dict[str, Any]]:
    scored_samples: list[dict[str, Any]] = []
    for sample in bundle.samples:
        similarity = compute_similarity(str(sample.get("reference_display", "")), str(sample.get("prediction_display", "")))
        repetition_score = compute_repetition_score(str(sample.get("prediction", "")))
        enriched = dict(sample)
        enriched["similarity"] = similarity
        enriched["repetition_score"] = repetition_score
        scored_samples.append(enriched)

    repetition_case = max(scored_samples, key=lambda item: (float(item["repetition_score"]), -float(item["similarity"])))
    good_candidates = [item for item in scored_samples if item["id"] != repetition_case["id"]]
    good_case = max(good_candidates, key=lambda item: (float(item["similarity"]), -float(item["repetition_score"])))
    awkward_candidates = [item for item in scored_samples if item["id"] not in {repetition_case["id"], good_case["id"]}]
    awkward_case = min(awkward_candidates, key=lambda item: (float(item["similarity"]), -float(item["repetition_score"])))

    return [
        {
            "direction": bundle.direction,
            "strategy": bundle.strategy_key,
            "category": "good",
            **good_case,
        },
        {
            "direction": bundle.direction,
            "strategy": bundle.strategy_key,
            "category": "repetitive",
            **repetition_case,
        },
        {
            "direction": bundle.direction,
            "strategy": bundle.strategy_key,
            "category": "awkward_or_undertranslated",
            **awkward_case,
        },
    ]


def export_case_examples(output_dir: Path, bundles_by_direction: dict[str, list[RunBundle]]) -> tuple[Path, Path]:
    best_zh = max(bundles_by_direction["zh2en"], key=lambda item: item.test_bleu)
    best_en = max(bundles_by_direction["en2zh"], key=lambda item: item.test_bleu)
    selected_cases = select_case_examples(best_zh) + select_case_examples(best_en)

    json_path = output_dir / "strategy_case_examples.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(selected_cases, handle, indent=2, ensure_ascii=False)

    markdown_lines = ["# Strategy Case Examples", ""]
    for direction in ("zh2en", "en2zh"):
        markdown_lines.append(f"## {direction}")
        markdown_lines.append("")
        direction_cases = [item for item in selected_cases if item["direction"] == direction]
        for case in direction_cases:
            markdown_lines.append(f"### {case['category']} | {DISPLAY_LABELS[str(case['strategy'])]} | {case['id']}")
            markdown_lines.append(f"- Similarity: {float(case['similarity']):.4f}")
            markdown_lines.append(f"- Repetition score: {float(case['repetition_score']):.4f}")
            markdown_lines.append(f"- Source: {case.get('src_display', '')}")
            markdown_lines.append(f"- Reference: {case.get('reference_display', '')}")
            markdown_lines.append(f"- Prediction: {case.get('prediction_display', '')}")
            markdown_lines.append("")

    markdown_path = output_dir / "strategy_case_examples.md"
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")
    return json_path, markdown_path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    zh_bundles = parse_run_specs(args.zh_run, direction="zh2en")
    en_bundles = parse_run_specs(args.en_run, direction="en2zh")

    export_dev_bleu_curve(
        args.output_dir,
        bundles=zh_bundles,
        stem="fig1_zh2en_strategy_dev_bleu_curve",
        title="zh2en Strategy Comparison: Dev BLEU by Epoch",
    )
    export_metric_bar(
        args.output_dir,
        bundles=zh_bundles,
        stem="fig2_zh2en_strategy_test_bleu_bar",
        title="zh2en Strategy Comparison: Test BLEU",
        ylabel="Test BLEU",
        value_getter=lambda bundle: bundle.test_bleu,
    )
    export_metric_bar(
        args.output_dir,
        bundles=zh_bundles,
        stem="fig3_zh2en_strategy_epoch_time_bar",
        title="zh2en Strategy Comparison: Average Epoch Time",
        ylabel="Average Epoch Time (s)",
        value_getter=lambda bundle: bundle.avg_epoch_seconds,
    )

    export_dev_bleu_curve(
        args.output_dir,
        bundles=en_bundles,
        stem="fig4_en2zh_strategy_dev_bleu_curve",
        title="en2zh Strategy Comparison: Dev BLEU by Epoch",
    )
    export_metric_bar(
        args.output_dir,
        bundles=en_bundles,
        stem="fig5_en2zh_strategy_test_bleu_bar",
        title="en2zh Strategy Comparison: Test BLEU",
        ylabel="Test BLEU",
        value_getter=lambda bundle: bundle.test_bleu,
    )
    export_metric_bar(
        args.output_dir,
        bundles=en_bundles,
        stem="fig6_en2zh_strategy_epoch_time_bar",
        title="en2zh Strategy Comparison: Average Epoch Time",
        ylabel="Average Epoch Time (s)",
        value_getter=lambda bundle: bundle.avg_epoch_seconds,
    )

    export_summary_csv(args.output_dir, zh_bundles + en_bundles)
    export_case_examples(args.output_dir, {"zh2en": zh_bundles, "en2zh": en_bundles})
    print(f"Generated node13 strategy assets under {args.output_dir}")


if __name__ == "__main__":
    main()
