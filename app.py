"""
功能概述：
本文件提供 Transformer 中英机器翻译项目的 Streamlit 交互页面。
页面支持选择方向、选择权重、输入文本并直接查看翻译结果。

输入输出说明：
- 输入：`outputs/` 下的 checkpoint、用户输入文本、翻译方向和解码参数。
- 输出：网页中的推理状态、实际送入模型的文本、译文结果与权重摘要。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.inference import (
    TranslatorBundle,
    discover_checkpoint_paths,
    infer_use_case_from_path,
    load_translator_bundle,
    translate_single_text,
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATA_ROOT = PROJECT_ROOT / "data"


def build_checkpoint_options(checkpoints: list[Path]) -> dict[str, Path]:
    """把 checkpoint 路径转换为适合下拉框展示的标签。"""
    options: dict[str, Path] = {}
    for path in checkpoints:
        label = f"{path.parent.name} / {path.name}"
        options[label] = path
    return options


def resolve_metrics_path(checkpoint_path: Path) -> Path:
    """根据 checkpoint 所在目录推断 `metrics.json` 路径。"""
    return checkpoint_path.parent / "metrics.json"


def resolve_eval_metrics_path(checkpoint_path: Path) -> Path:
    """根据 checkpoint 所在目录推断 `eval_metrics.json` 路径。"""
    return checkpoint_path.parent / "eval_metrics.json"


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    """安全读取 JSON 文件。"""
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def render_checkpoint_summary(checkpoint_path: Path) -> None:
    """展示选中权重的摘要信息。"""
    st.write(f"当前权重：`{checkpoint_path}`")

    metrics = load_json_if_exists(resolve_metrics_path(checkpoint_path))
    eval_metrics = load_json_if_exists(resolve_eval_metrics_path(checkpoint_path))
    inferred_use_case = infer_use_case_from_path(checkpoint_path)
    inferred_profile = "interactive" if inferred_use_case == "ui" else "formal"
    inferred_tokenizer_type = "sentencepiece" if inferred_use_case == "ui" else "word"

    meta_cols = st.columns(3)
    meta_cols[0].metric("权重用途", metrics.get("use_case", inferred_use_case) if metrics else inferred_use_case)
    meta_cols[1].metric("数据档", metrics.get("profile", inferred_profile) if metrics else inferred_profile)
    meta_cols[2].metric("Tokenizer", metrics.get("tokenizer_type", inferred_tokenizer_type) if metrics else inferred_tokenizer_type)

    if metrics:
        cols = st.columns(4)
        cols[0].metric("最佳 Epoch", metrics.get("best_epoch", "-"))
        cols[1].metric("最佳 Dev BLEU", f"{metrics.get('best_dev_bleu', 0.0):.2f}")
        cols[2].metric("训练样本数", metrics.get("dataset", {}).get("train_size", "-"))
        cols[3].metric("耗时", f"{metrics.get('elapsed_seconds', 0.0):.1f}s")

    if eval_metrics:
        cols = st.columns(4)
        cols[0].metric("Dev BLEU", f"{eval_metrics.get('dev', {}).get('bleu', 0.0):.2f}")
        cols[1].metric("Test BLEU", f"{eval_metrics.get('test', {}).get('bleu', 0.0):.2f}")
        cols[2].metric("Dev Loss", f"{eval_metrics.get('dev', {}).get('loss', 0.0):.4f}")
        cols[3].metric("Test Loss", f"{eval_metrics.get('test', {}).get('loss', 0.0):.4f}")
        if "interactive_dev" in eval_metrics:
            st.metric("交互验证 BLEU", f"{eval_metrics['interactive_dev'].get('bleu', 0.0):.2f}")
    elif not metrics:
        st.info("当前权重目录中没有发现 `metrics.json` 或 `eval_metrics.json`。")


@st.cache_resource(show_spinner=False)
def cached_translator_bundle(
    checkpoint_path: str,
    direction: str,
    data_root: str,
    device_preference: str,
) -> TranslatorBundle:
    """缓存已加载的模型与词表，避免每次页面重跑都重复加载大权重。"""
    return load_translator_bundle(
        checkpoint_path=checkpoint_path,
        direction=direction,
        data_root=data_root,
        device_preference=device_preference,
    )


def main() -> None:
    """构建并运行 Streamlit 页面。"""
    st.set_page_config(page_title="Transformer 机器翻译交互页", layout="wide")
    st.title("Transformer 机器翻译交互页")
    st.caption("选择翻译方向与权重文件，输入文本后直接查看译文。")

    st.sidebar.header("参数面板")
    direction = st.sidebar.radio("翻译方向", options=["zh2en", "en2zh"], index=0, horizontal=True)
    checkpoints = discover_checkpoint_paths(OUTPUTS_DIR, direction=direction)
    option_map = build_checkpoint_options(checkpoints)
    option_labels = list(option_map.keys())

    if not option_labels:
        st.error(f"当前没有发现方向 `{direction}` 的可用 checkpoint。")
        return

    selected_label = st.sidebar.selectbox("发现的权重文件", option_labels, index=0)
    custom_checkpoint = st.sidebar.text_input("或手动输入权重路径", value="")
    device_preference = st.sidebar.radio("推理设备", options=["auto", "cpu", "cuda"], index=0, horizontal=True)
    beam_size = st.sidebar.slider("Beam Size", min_value=1, max_value=8, value=4, step=1)
    length_penalty = st.sidebar.slider("Length Penalty", min_value=0.1, max_value=1.5, value=0.6, step=0.1)
    max_len = st.sidebar.slider("最大生成长度", min_value=8, max_value=160, value=80, step=4)
    if st.sidebar.button("清空模型缓存"):
        st.cache_resource.clear()

    input_placeholder = "请输入已分词中文，或直接输入自然中文句子" if direction == "zh2en" else "Please enter an English sentence."
    input_text = st.text_area("输入文本", value="", height=180, placeholder=input_placeholder)

    selected_checkpoint = Path(custom_checkpoint).expanduser() if custom_checkpoint.strip() else option_map[selected_label]
    selected_checkpoint = selected_checkpoint.resolve()

    left_col, right_col = st.columns([1.0, 1.2])

    with left_col:
        st.subheader("权重信息")
        if not selected_checkpoint.exists():
            st.error("所选权重文件不存在。")
        else:
            render_checkpoint_summary(selected_checkpoint)

    with right_col:
        st.subheader("翻译结果")
        if st.button("开始翻译", type="primary", use_container_width=True):
            if not input_text.strip():
                st.warning("输入文本为空。")
            elif not selected_checkpoint.exists():
                st.error("所选权重文件不存在。")
            else:
                try:
                    with st.spinner("正在加载模型并执行翻译..."):
                        translator_bundle = cached_translator_bundle(
                            checkpoint_path=str(selected_checkpoint),
                            direction=direction,
                            data_root=str(DATA_ROOT),
                            device_preference=device_preference,
                        )
                        result = translate_single_text(
                            translator_bundle=translator_bundle,
                            text=input_text,
                            beam_size=beam_size,
                            length_penalty=length_penalty,
                            max_len=max_len,
                        )
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                else:
                    cols = st.columns(4)
                    cols[0].metric("方向", result["direction"])
                    cols[1].metric("设备", result["device"])
                    cols[2].metric("Checkpoint Epoch", result["checkpoint_epoch"] or "-")
                    cols[3].metric("Beam / LP", f"{result['beam_size']} / {result['length_penalty']}")

                    meta_cols = st.columns(3)
                    meta_cols[0].metric("权重用途", result["use_case"])
                    meta_cols[1].metric("数据档", result["profile"])
                    meta_cols[2].metric("Tokenizer", result["tokenizer_type"])

                    st.markdown("**实际送入模型的文本**")
                    st.code(result["normalized_source_text"], language="text")
                    if result["profile"] == "formal" and result["normalized_source_text"] != " ".join(input_text.strip().split()):
                        st.caption("说明：当前输入未按训练语料格式分词，页面已做最小可用兜底归一化。")

                    st.markdown("**译文（模型原始输出）**")
                    st.code(result["prediction_raw"], language="text")

                    st.markdown("**译文（展示友好形式）**")
                    st.code(result["prediction_display"], language="text")


if __name__ == "__main__":
    main()
