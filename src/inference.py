"""
功能概述：
本文件提供 Transformer 机器翻译项目的推理与 BLEU 评测能力，包括 beam search 解码、
批量翻译记录和保存预测样例。

输入输出说明：
- 输入：训练好的模型、方向化数据 bundle、源句文本或平行语料记录。
- 输出：翻译结果、BLEU 分数以及面向报告展示的样例 JSON 数据。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import torch
import torch.nn.functional as F

from src.constants import (
    FORMAL_PROFILE,
    INTERACTIVE_PROFILE,
    TOKENIZER_SENTENCEPIECE,
    TOKENIZER_WORD,
    USE_CASE_EXPERIMENT,
    USE_CASE_UI,
)
from src.data import ParallelRecord, PreparedDataBundle, load_bundle
from src.model import Seq2SeqTransformer
from src.model import build_model_from_config
from src.utils import is_cjk, maybe_detokenize_for_display, select_device


def infer_bleu_tokenize_mode(predictions: list[str], references: list[str]) -> str:
    """根据文本形态推断更合适的 BLEU tokenization 模式。"""
    texts = [*predictions, *references]
    if not texts:
        return "none"

    cjk_count = sum(1 for text in texts if any(is_cjk(character) for character in text))
    if cjk_count == 0:
        return "none"

    average_whitespace_tokens = sum(max(len(text.split()), 1) for text in texts) / len(texts)
    if average_whitespace_tokens <= 1.2:
        return "zh"
    return "none"


def _tokenize_for_fallback(text: str, tokenize_mode: str) -> list[str]:
    """为 fallback BLEU 计算准备 token 序列。"""
    if tokenize_mode == "zh":
        return [character for character in text.strip() if not character.isspace()]
    return text.split()


def compute_bleu(predictions: list[str], references: list[str], tokenize_mode: str = "auto") -> float:
    """使用 `sacrebleu` 计算 corpus BLEU。"""
    if tokenize_mode == "auto":
        tokenize_mode = infer_bleu_tokenize_mode(predictions, references)

    try:
        import sacrebleu
    except ImportError as error:
        _ = error
        return compute_fallback_bleu(predictions, references, tokenize_mode=tokenize_mode)

    bleu = sacrebleu.corpus_bleu(predictions, [references], tokenize=tokenize_mode)
    return float(bleu.score)


def compute_fallback_bleu(predictions: list[str], references: list[str], tokenize_mode: str = "none") -> float:
    """
    当 `sacrebleu` 不可用时，退化为一个简单的 corpus BLEU-4 计算实现。

    该实现用于 smoke test 与离线容错，正式实验结果仍优先使用 `sacrebleu`。
    """
    precisions: list[float] = []
    prediction_length = 0
    reference_length = 0

    for n in range(1, 5):
        clipped_matches = 0
        total_predicted = 0
        for prediction, reference in zip(predictions, references):
            pred_tokens = _tokenize_for_fallback(prediction, tokenize_mode)
            ref_tokens = _tokenize_for_fallback(reference, tokenize_mode)
            prediction_length += len(pred_tokens) if n == 1 else 0
            reference_length += len(ref_tokens) if n == 1 else 0
            pred_ngrams = Counter(tuple(pred_tokens[index : index + n]) for index in range(max(len(pred_tokens) - n + 1, 0)))
            ref_ngrams = Counter(tuple(ref_tokens[index : index + n]) for index in range(max(len(ref_tokens) - n + 1, 0)))
            total_predicted += sum(pred_ngrams.values())
            for ngram, count in pred_ngrams.items():
                clipped_matches += min(count, ref_ngrams.get(ngram, 0))

        precisions.append((clipped_matches + 1.0) / (total_predicted + 1.0))

    if prediction_length == 0:
        return 0.0
    brevity_penalty = 1.0 if prediction_length > reference_length else math.exp(1.0 - (reference_length / max(prediction_length, 1)))
    bleu = brevity_penalty * math.exp(sum(math.log(precision) for precision in precisions) / 4.0)
    return float(bleu * 100.0)


@dataclass
class TranslationResult:
    """保存一批翻译结果及对应参考文本。"""
    predictions: list[str]
    references: list[str]
    bleu: float


@dataclass
class TranslatorBundle:
    """保存单个 checkpoint 推理所需的完整上下文。"""
    checkpoint_path: Path
    direction: str
    data_root: Path
    device: torch.device
    checkpoint: dict[str, Any]
    model: Seq2SeqTransformer
    bundle: PreparedDataBundle


def discover_checkpoint_paths(outputs_dir: str | Path, direction: str | None = None) -> list[Path]:
    """扫描 outputs 目录中的 `best.pt` 和 `last.pt`，可按方向筛选。"""
    outputs_dir = Path(outputs_dir)
    checkpoints = [path for path in outputs_dir.rglob("*.pt") if path.name in {"best.pt", "last.pt"}]
    if direction is not None:
        checkpoints = [path for path in checkpoints if infer_direction_from_path(path) == direction]

    non_smoke_checkpoints = [path for path in checkpoints if not path.parent.name.startswith("smoke_")]
    if non_smoke_checkpoints:
        checkpoints = non_smoke_checkpoints

    checkpoints.sort(
        key=lambda path: (
            infer_use_case_from_path(path) != USE_CASE_UI,
            -load_checkpoint_quality_score(path),
            path.name != "best.pt",
            str(path),
        )
    )
    return checkpoints


def infer_direction_from_path(checkpoint_path: str | Path) -> str | None:
    """根据路径名称推断方向标识。"""
    path_string = str(checkpoint_path).lower()
    if "zh2en" in path_string:
        return "zh2en"
    if "en2zh" in path_string:
        return "en2zh"
    return None


def infer_use_case_from_path(checkpoint_path: str | Path) -> str:
    """根据路径名称粗略推断交互权重还是实验权重。"""
    path_string = str(checkpoint_path).lower()
    if "ui_spm" in path_string or "interactive" in path_string:
        return USE_CASE_UI
    return USE_CASE_EXPERIMENT


def load_checkpoint_quality_score(checkpoint_path: str | Path) -> float:
    """读取 checkpoint 所在目录的指标，供 UI 默认排序使用。"""
    metrics_path = Path(checkpoint_path).parent / "metrics.json"
    if not metrics_path.exists():
        return -1.0
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return -1.0

    score = payload.get("best_dev_bleu")
    if isinstance(score, (int, float)):
        return float(score)
    return -1.0


def _tokenize_unsegmented_chinese_text(text: str) -> list[str]:
    """
    对未分词中文做最小可用兜底。

    这里按“中文单字 / 连续英数串 / 单个标点”拆分，目的是让 UI 在用户直接粘贴自然中文时
    仍然能产出可用输入，而不是把整句当成一个 OOV token。
    """
    tokens: list[str] = []
    current_ascii: list[str] = []

    def flush_ascii() -> None:
        if current_ascii:
            tokens.append("".join(current_ascii))
            current_ascii.clear()

    for character in text.strip():
        if character.isspace():
            flush_ascii()
            continue
        if is_cjk(character):
            flush_ascii()
            tokens.append(character)
            continue
        if character.isascii() and character.isalnum():
            current_ascii.append(character.lower())
            continue
        flush_ascii()
        tokens.append(character)

    flush_ascii()
    return tokens


def normalize_formal_source_text(text: str, direction: str) -> str:
    """formal 权重下的输入归一化，保留当前词级模型的兼容路径。"""
    stripped = " ".join(text.strip().split())
    if not stripped:
        raise ValueError("Input text is empty.")

    if direction == "zh2en":
        if " " in stripped:
            return stripped
        return " ".join(_tokenize_unsegmented_chinese_text(stripped))

    return stripped.lower()


def normalize_interactive_source_text(text: str, direction: str) -> str:
    """interactive 权重下的输入归一化，直接接收自然文本。"""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Input text is empty.")

    if direction == "zh2en":
        return "".join(stripped.split())
    return " ".join(stripped.split()).lower()


def load_translator_bundle(
    checkpoint_path: str | Path,
    direction: str,
    data_root: str | Path,
    device_preference: str,
) -> TranslatorBundle:
    """加载 checkpoint、模型与方向化数据，用于交互推理。"""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = select_device(device_preference)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_direction = str(checkpoint.get("args", {}).get("direction", "")).strip()
    checkpoint_profile = str(checkpoint.get("profile", checkpoint.get("args", {}).get("data_profile", FORMAL_PROFILE))).strip() or FORMAL_PROFILE
    if checkpoint_direction and checkpoint_direction != direction:
        raise ValueError(
            f"Checkpoint direction mismatch: selected `{direction}`, but checkpoint was trained for `{checkpoint_direction}`."
        )

    model = build_model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    prepared_bundle = load_bundle(data_root, direction, data_profile=checkpoint_profile)
    return TranslatorBundle(
        checkpoint_path=checkpoint_path,
        direction=direction,
        data_root=Path(data_root),
        device=device,
        checkpoint=checkpoint,
        model=model,
        bundle=prepared_bundle,
    )


def translate_single_text(
    translator_bundle: TranslatorBundle,
    text: str,
    beam_size: int,
    length_penalty: float,
    max_len: int,
) -> dict[str, Any]:
    """对单条文本执行翻译，并返回适合 UI 展示的结果结构。"""
    profile = str(translator_bundle.checkpoint.get("profile", translator_bundle.bundle.profile))
    tokenizer_type = str(translator_bundle.checkpoint.get("tokenizer_type", translator_bundle.bundle.tokenizer_type))
    use_case = str(translator_bundle.checkpoint.get("use_case", translator_bundle.bundle.use_case))

    if profile == INTERACTIVE_PROFILE or tokenizer_type == TOKENIZER_SENTENCEPIECE:
        normalized_source = normalize_interactive_source_text(text=text, direction=translator_bundle.direction)
    else:
        normalized_source = normalize_formal_source_text(text=text, direction=translator_bundle.direction)

    prediction = beam_search_decode(
        model=translator_bundle.model,
        bundle=translator_bundle.bundle,
        source_text=normalized_source,
        device=translator_bundle.device,
        beam_size=beam_size,
        length_penalty=length_penalty,
        max_len=max_len,
    )
    return {
        "direction": translator_bundle.direction,
        "device": str(translator_bundle.device),
        "checkpoint_path": str(translator_bundle.checkpoint_path),
        "checkpoint_epoch": translator_bundle.checkpoint.get("epoch"),
        "profile": profile,
        "tokenizer_type": tokenizer_type,
        "use_case": use_case,
        "normalized_source_text": normalized_source,
        "source_display": maybe_detokenize_for_display(normalized_source),
        "prediction_raw": prediction,
        "prediction_display": maybe_detokenize_for_display(prediction),
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "max_len": max_len,
    }


def encode_source_text(bundle: PreparedDataBundle, text: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """把一条源语言文本编码成模型可用的张量与 padding mask。"""
    src_ids = bundle.src_vocab.encode(text, bundle.max_src_len)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_padding_mask = src_tensor.eq(bundle.src_vocab.pad_idx)
    return src_tensor, src_padding_mask


@torch.no_grad()
def beam_search_decode(
    model: Seq2SeqTransformer,
    bundle: PreparedDataBundle,
    source_text: str,
    device: torch.device,
    beam_size: int,
    length_penalty: float,
    max_len: int,
) -> str:
    """对单条源语言句子执行 beam search。"""
    src_tensor, src_padding_mask = encode_source_text(bundle=bundle, text=source_text, device=device)
    memory = model.encode(src_tensor, src_padding_mask)

    beams: list[tuple[list[int], float]] = [([bundle.tgt_vocab.bos_idx], 0.0)]
    completed: list[tuple[list[int], float]] = []

    def normalized_score(token_ids: list[int], score: float) -> float:
        length = max(len(token_ids) - 1, 1)
        denominator = ((5.0 + length) / 6.0) ** length_penalty
        return score / denominator

    for _ in range(max_len - 1):
        candidates: list[tuple[list[int], float]] = []
        all_finished = True
        for token_ids, score in beams:
            if token_ids[-1] == bundle.tgt_vocab.eos_idx:
                completed.append((token_ids, score))
                candidates.append((token_ids, score))
                continue

            all_finished = False
            tgt_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
            tgt_padding_mask = tgt_tensor.eq(bundle.tgt_vocab.pad_idx)
            logits = model.decode(
                tgt_tokens=tgt_tensor,
                memory=memory,
                tgt_padding_mask=tgt_padding_mask,
                memory_key_padding_mask=src_padding_mask,
            )
            log_probs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
            top_log_probs, top_indices = torch.topk(log_probs, k=beam_size)
            for log_prob, index in zip(top_log_probs.tolist(), top_indices.tolist()):
                candidates.append((token_ids + [index], score + float(log_prob)))

        if all_finished:
            break

        candidates.sort(key=lambda item: normalized_score(item[0], item[1]), reverse=True)
        beams = candidates[:beam_size]

    if completed:
        best_tokens, best_score = max(completed, key=lambda item: normalized_score(item[0], item[1]))
    else:
        best_tokens, best_score = max(beams, key=lambda item: normalized_score(item[0], item[1]))

    _ = best_score
    decoded_tokens = bundle.tgt_vocab.decode(best_tokens)
    if isinstance(decoded_tokens, str):
        return decoded_tokens
    return " ".join(decoded_tokens)


@torch.no_grad()
def translate_records(
    model: Seq2SeqTransformer,
    bundle: PreparedDataBundle,
    records: list[ParallelRecord],
    device: torch.device,
    beam_size: int,
    length_penalty: float,
    max_len: int,
) -> TranslationResult:
    """批量翻译一组平行语料记录，并计算 BLEU。"""
    predictions = [
        beam_search_decode(
            model=model,
            bundle=bundle,
            source_text=record.src,
            device=device,
            beam_size=beam_size,
            length_penalty=length_penalty,
            max_len=max_len,
        )
        for record in records
    ]
    references = [record.tgt for record in records]
    return TranslationResult(
        predictions=predictions,
        references=references,
        bleu=compute_bleu(predictions, references, tokenize_mode="auto"),
    )


def build_sample_translations(
    records: list[ParallelRecord],
    predictions: list[str],
    limit: int = 10,
) -> list[dict[str, Any]]:
    """把翻译结果整理成报告与 README 可直接引用的样例结构。"""
    samples: list[dict[str, Any]] = []
    for record, prediction in list(zip(records, predictions))[:limit]:
        samples.append(
            {
                "id": record.sample_id,
                "src": record.src,
                "reference": record.tgt,
                "prediction": prediction,
                "src_display": maybe_detokenize_for_display(record.src),
                "reference_display": maybe_detokenize_for_display(record.tgt),
                "prediction_display": maybe_detokenize_for_display(prediction),
            }
        )
    return samples
