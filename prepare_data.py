"""
功能概述：
本文件负责下载、校验、解压并整理 NiuTrans 中英平行语料，最终生成 formal/interactive
两种数据档下的双方向训练、验证、测试数据与 tokenizer 资产。

输入输出说明：
- 输入：官方 `sample.tar.gz` 下载地址、缓存目录、数据根目录、切分种子、数据档参数与
  可选的口语补充平行集。
- 输出：
  - formal：`data/processed/zh2en` 与 `data/processed/en2zh`
  - interactive：`data/processed/interactive/zh2en` 与 `data/processed/interactive/en2zh`
"""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np

from src.constants import (
    DEFAULT_ARCHIVE_NAME,
    DEFAULT_ARCHIVE_URL,
    DEFAULT_DEV_SIZE,
    DEFAULT_EXTRACTION_DIRNAME,
    DEFAULT_INTERACTIVE_OVERSAMPLE,
    DEFAULT_INTERACTIVE_PAIRS_PATH,
    DEFAULT_INTERACTIVE_VAL_SIZE,
    DEFAULT_MAX_SRC_LEN,
    DEFAULT_MAX_TGT_LEN,
    DEFAULT_MIN_FREQ,
    DEFAULT_SEED,
    DEFAULT_SENTENCEPIECE_MODEL_TYPE,
    DEFAULT_SENTENCEPIECE_VOCAB_SIZE,
    DEFAULT_TEST_SIZE,
    DEV_BASENAME,
    FORMAL_PROFILE,
    INTERACTIVE_PROFILE,
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    TOKENIZER_SENTENCEPIECE,
    TOKENIZER_WORD,
    REQUIRED_ARCHIVE_BASENAMES,
    TEST_REFERENCE_BASENAME,
    TEST_SOURCE_BASENAME,
    TRAIN_CHINESE_BASENAMES,
    TRAIN_ENGLISH_BASENAMES,
    UNK_TOKEN,
    USE_CASE_EXPERIMENT,
    USE_CASE_UI,
)
from src.data import ParallelRecord, build_vocabulary, write_jsonl
from src.utils import maybe_detokenize_for_display, save_json


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Prepare the NiuTrans Transformer machine translation dataset.")
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Root directory for prepared data.")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"), help="Cache directory for downloads.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for reproducible splits.")
    parser.add_argument("--dev-size", type=int, default=DEFAULT_DEV_SIZE, help="Dev size for en2zh split.")
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE, help="Test size for en2zh split.")
    parser.add_argument("--max-src-len", type=int, default=DEFAULT_MAX_SRC_LEN, help="Maximum source length.")
    parser.add_argument("--max-tgt-len", type=int, default=DEFAULT_MAX_TGT_LEN, help="Maximum target length.")
    parser.add_argument("--archive-url", type=str, default=DEFAULT_ARCHIVE_URL, help="Official archive URL.")
    parser.add_argument("--min-freq", type=int, default=DEFAULT_MIN_FREQ, help="Minimum token frequency.")
    parser.add_argument("--force-download", action="store_true", help="Re-download the archive even if cached.")
    parser.add_argument(
        "--data-profile",
        choices=(FORMAL_PROFILE, INTERACTIVE_PROFILE),
        default=FORMAL_PROFILE,
        help="Prepared data profile.",
    )
    parser.add_argument(
        "--interactive-pairs",
        type=Path,
        default=Path(DEFAULT_INTERACTIVE_PAIRS_PATH),
        help="Path to the fixed interactive bilingual phrase TSV.",
    )
    parser.add_argument(
        "--interactive-val-size",
        type=int,
        default=DEFAULT_INTERACTIVE_VAL_SIZE,
        help="Held-out conversational validation size for the interactive profile.",
    )
    parser.add_argument(
        "--interactive-oversample",
        type=int,
        default=DEFAULT_INTERACTIVE_OVERSAMPLE,
        help="Oversampling factor for conversational training pairs in the interactive profile.",
    )
    parser.add_argument(
        "--spm-vocab-size",
        type=int,
        default=DEFAULT_SENTENCEPIECE_VOCAB_SIZE,
        help="SentencePiece vocabulary size used by the interactive profile.",
    )
    parser.add_argument(
        "--spm-model-type",
        type=str,
        default=DEFAULT_SENTENCEPIECE_MODEL_TYPE,
        help="SentencePiece model type used by the interactive profile.",
    )
    return parser.parse_args()


def download_archive(url: str, destination: Path, force_download: bool) -> Path:
    """下载官方数据压缩包。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force_download:
        return destination

    print(f"Downloading dataset archive from {url}")
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        handle.write(response.read())
    return destination


def verify_archive(path: Path) -> set[str]:
    """校验 tar.gz 能否正常读取，并检查关键文件是否存在。"""
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
    basenames = {Path(member.name).name for member in members if member.isfile()}
    missing = REQUIRED_ARCHIVE_BASENAMES - basenames
    if missing:
        raise RuntimeError(f"Archive verification failed, missing required files: {sorted(missing)}")
    if not any(name in basenames for name in TRAIN_CHINESE_BASENAMES):
        raise RuntimeError("Archive verification failed, no Chinese training file was found.")
    if not any(name in basenames for name in TRAIN_ENGLISH_BASENAMES):
        raise RuntimeError("Archive verification failed, no English training file was found.")
    return basenames


def verify_extracted_root(root: Path) -> set[str]:
    """校验已有解压目录或仓库副本中是否存在关键文件。"""
    if not root.exists():
        raise FileNotFoundError(f"Extraction root does not exist: {root}")

    basenames = {path.name for path in root.rglob("*") if path.is_file()}
    missing = REQUIRED_ARCHIVE_BASENAMES - basenames
    if missing:
        raise RuntimeError(f"Extracted root verification failed, missing required files: {sorted(missing)}")
    if not any(name in basenames for name in TRAIN_CHINESE_BASENAMES):
        raise RuntimeError("Extracted root verification failed, no Chinese training file was found.")
    if not any(name in basenames for name in TRAIN_ENGLISH_BASENAMES):
        raise RuntimeError("Extracted root verification failed, no English training file was found.")
    return basenames


def extract_archive(path: Path, output_dir: Path) -> Path:
    """解压归档文件并返回解压根目录。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:gz") as archive:
        archive.extractall(output_dir)
    return output_dir


def locate_file(root: Path, candidates: tuple[str, ...] | list[str] | set[str] | str) -> Path:
    """在解压目录下按 basename 搜索目标文件。"""
    candidate_names = {candidates} if isinstance(candidates, str) else set(candidates)
    for path in root.rglob("*"):
        if path.is_file() and path.name in candidate_names:
            return path
    raise FileNotFoundError(f"Could not locate any of the following files under {root}: {sorted(candidate_names)}")


def read_non_empty_lines(path: Path) -> list[str]:
    """读取文本文件并去掉空白行。"""
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def read_parallel_lines(src_path: Path, tgt_path: Path) -> list[ParallelRecord]:
    """读取双语训练文件，并按行配对。"""
    src_lines = read_non_empty_lines(src_path)
    tgt_lines = read_non_empty_lines(tgt_path)
    if len(src_lines) != len(tgt_lines):
        raise RuntimeError(
            f"Parallel training files have different lengths: {src_path}={len(src_lines)}, {tgt_path}={len(tgt_lines)}"
        )

    records = []
    for index, (src, tgt) in enumerate(zip(src_lines, tgt_lines)):
        records.append(ParallelRecord(sample_id=f"train-{index:06d}", src=src, tgt=tgt))
    return records


def parse_official_dev_file(path: Path) -> list[ParallelRecord]:
    """
    解析官方 zh->en dev 文件。

    格式为“源句 / 空行 / 参考译文”的重复块，因此按空行分块后每块必须有两行非空文本。
    """
    lines = read_non_empty_lines(path)
    if len(lines) % 2 != 0:
        raise RuntimeError(f"Unexpected odd number of non-empty lines in {path}: {len(lines)}")

    records: list[ParallelRecord] = []
    for pair_index, index in enumerate(range(0, len(lines), 2)):
        src = lines[index]
        tgt = lines[index + 1]
        records.append(ParallelRecord(sample_id=f"dev-{pair_index:06d}", src=src, tgt=tgt))
    return records


def parse_official_test_files(src_path: Path, ref_path: Path) -> list[ParallelRecord]:
    """解析官方 zh->en 测试源句和参考译文。"""
    src_lines = read_non_empty_lines(src_path)
    ref_lines = read_non_empty_lines(ref_path)
    if len(ref_lines) == len(src_lines) * 2:
        # 参考文件中按“源句 + 参考译文”交替出现时，只保留参考译文行。
        ref_lines = [ref_lines[index] for index in range(1, len(ref_lines), 2)]
    elif len(ref_lines) != len(src_lines):
        raise RuntimeError(
            f"Official test source/reference lengths differ: {src_path}={len(src_lines)}, {ref_path}={len(ref_lines)}"
        )

    records = []
    for index, (src, tgt) in enumerate(zip(src_lines, ref_lines)):
        records.append(ParallelRecord(sample_id=f"test-{index:06d}", src=src, tgt=tgt))
    return records


def reverse_records(records: list[ParallelRecord], prefix: str) -> list[ParallelRecord]:
    """将双语样本方向翻转。"""
    return [
        ParallelRecord(sample_id=f"{prefix}-{index:06d}", src=record.tgt, tgt=record.src)
        for index, record in enumerate(records)
    ]


def normalize_english_text(text: str) -> str:
    """规范化英文文本，保持空格分词和小写格式。"""
    return " ".join(text.strip().lower().split())


def normalize_chinese_text(text: str) -> str:
    """规范化中文文本，去掉训练语料中的分词空格，转为自然中文串。"""
    return maybe_detokenize_for_display(" ".join(text.strip().split()))


def normalize_text_by_language(text: str, language: str) -> str:
    """按语言类型规范化文本。"""
    if language == "zh":
        return normalize_chinese_text(text)
    if language == "en":
        return normalize_english_text(text)
    raise ValueError(f"Unsupported language: {language}")


def parse_interactive_pairs(path: Path) -> list[tuple[str, str]]:
    """读取固定口语补充平行集，格式为 `中文<TAB>英文`。"""
    if not path.exists():
        raise FileNotFoundError(f"Interactive phrase file not found: {path}")

    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_index, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) != 2:
                raise RuntimeError(f"Interactive pairs TSV must have exactly 2 columns, got {len(fields)} at line {line_index}")
            chinese, english = fields
            pairs.append((normalize_chinese_text(chinese), normalize_english_text(english)))
    if len(pairs) < 64:
        raise RuntimeError("Interactive phrase file is too small; expected a substantially larger fixed supplement set.")
    return pairs


def build_interactive_pair_records(
    pairs: list[tuple[str, str]],
    direction: str,
    prefix: str,
) -> list[ParallelRecord]:
    """把固定口语补充集转换为指定方向的 ParallelRecord。"""
    records: list[ParallelRecord] = []
    for index, (chinese, english) in enumerate(pairs):
        if direction == "zh2en":
            src, tgt = chinese, english
        elif direction == "en2zh":
            src, tgt = english, chinese
        else:
            raise ValueError(f"Unsupported direction: {direction}")
        records.append(ParallelRecord(sample_id=f"{prefix}-{index:06d}", src=src, tgt=tgt))
    return records


def split_interactive_pairs(
    pairs: list[tuple[str, str]],
    seed: int,
    val_size: int,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """按固定随机种子把口语补充集拆分成训练部分和 held-out 验证部分。"""
    if val_size <= 0 or val_size >= len(pairs):
        raise ValueError(f"interactive_val_size must be between 1 and {len(pairs) - 1}, got {val_size}")

    permutation = np.random.default_rng(seed).permutation(len(pairs))
    val_indices = set(int(index) for index in permutation[:val_size])
    train_pairs = [pair for index, pair in enumerate(pairs) if index not in val_indices]
    val_pairs = [pair for index, pair in enumerate(pairs) if index in val_indices]
    return train_pairs, val_pairs


def oversample_records(records: list[ParallelRecord], factor: int, prefix: str) -> list[ParallelRecord]:
    """按固定倍率过采样口语训练样本。"""
    if factor <= 0:
        raise ValueError(f"interactive_oversample must be positive, got {factor}")

    oversampled: list[ParallelRecord] = []
    for repeat_index in range(factor):
        for record in records:
            oversampled.append(
                ParallelRecord(
                    sample_id=f"{prefix}-r{repeat_index}-{record.sample_id}",
                    src=record.src,
                    tgt=record.tgt,
                )
            )
    return oversampled


def convert_records_for_interactive(
    records: Iterable[ParallelRecord],
    src_language: str,
    tgt_language: str,
    prefix: str,
) -> list[ParallelRecord]:
    """把主语料记录转换为更适合自然输入的 interactive 文本形式。"""
    converted: list[ParallelRecord] = []
    for index, record in enumerate(records):
        converted.append(
            ParallelRecord(
                sample_id=f"{prefix}-{index:06d}",
                src=normalize_text_by_language(record.src, src_language),
                tgt=normalize_text_by_language(record.tgt, tgt_language),
            )
        )
    return converted


def _load_sentencepiece_module():
    try:
        import sentencepiece as spm
    except ImportError as error:  # noqa: BLE001
        raise RuntimeError(
            "sentencepiece is required for the interactive data profile. Install it in the active environment first."
        ) from error
    return spm


def train_sentencepiece_model(
    texts: list[str],
    model_prefix: Path,
    vocab_size: int,
    model_type: str,
) -> tuple[Path, Path]:
    """训练单个 SentencePiece 模型，并返回 `.model` / `.vocab` 路径。"""
    spm = _load_sentencepiece_module()

    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    corpus_path = model_prefix.parent / f"{model_prefix.name}.txt"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(text.strip() + "\n")

    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        pad_piece=PAD_TOKEN,
        bos_piece=BOS_TOKEN,
        eos_piece=EOS_TOKEN,
        unk_piece=UNK_TOKEN,
        normalization_rule_name="identity",
        hard_vocab_limit=False,
    )
    return model_prefix.with_suffix(".model"), model_prefix.with_suffix(".vocab")


def save_formal_direction_dataset(
    output_dir: Path,
    direction: str,
    train_records: list[ParallelRecord],
    dev_records: list[ParallelRecord],
    test_records: list[ParallelRecord],
    max_src_len: int,
    max_tgt_len: int,
    min_freq: int,
    seed: int,
) -> None:
    """写出 formal 档的 JSONL、词表和元信息。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    src_vocab = build_vocabulary((record.src for record in train_records), min_freq=min_freq)
    tgt_vocab = build_vocabulary((record.tgt for record in train_records), min_freq=min_freq)

    write_jsonl(output_dir / "train.jsonl", train_records)
    write_jsonl(output_dir / "dev.jsonl", dev_records)
    write_jsonl(output_dir / "test.jsonl", test_records)
    with (output_dir / "dev_sources.txt").open("w", encoding="utf-8") as handle:
        for record in dev_records:
            handle.write(f"{record.src}\n")
    with (output_dir / "test_sources.txt").open("w", encoding="utf-8") as handle:
        for record in test_records:
            handle.write(f"{record.src}\n")
    save_json(output_dir / "src_vocab.json", src_vocab.to_dict())
    save_json(output_dir / "tgt_vocab.json", tgt_vocab.to_dict())
    save_json(
        output_dir / "metadata.json",
        {
            "direction": direction,
            "profile": FORMAL_PROFILE,
            "tokenizer_type": TOKENIZER_WORD,
            "use_case": USE_CASE_EXPERIMENT,
            "train_size": len(train_records),
            "dev_size": len(dev_records),
            "test_size": len(test_records),
            "max_src_len": max_src_len,
            "max_tgt_len": max_tgt_len,
            "min_freq": min_freq,
            "seed": seed,
            "src_vocab_size": len(src_vocab),
            "tgt_vocab_size": len(tgt_vocab),
        },
    )


def save_interactive_direction_dataset(
    output_dir: Path,
    direction: str,
    train_records: list[ParallelRecord],
    dev_records: list[ParallelRecord],
    test_records: list[ParallelRecord],
    interactive_dev_records: list[ParallelRecord],
    max_src_len: int,
    max_tgt_len: int,
    seed: int,
    interactive_oversample: int,
    spm_vocab_size: int,
    spm_model_type: str,
) -> None:
    """写出 interactive 档的 JSONL、SentencePiece 模型和元信息。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train.jsonl", train_records)
    write_jsonl(output_dir / "dev.jsonl", dev_records)
    write_jsonl(output_dir / "test.jsonl", test_records)
    write_jsonl(output_dir / "interactive_dev.jsonl", interactive_dev_records)

    with (output_dir / "dev_sources.txt").open("w", encoding="utf-8") as handle:
        for record in dev_records:
            handle.write(f"{record.src}\n")
    with (output_dir / "test_sources.txt").open("w", encoding="utf-8") as handle:
        for record in test_records:
            handle.write(f"{record.src}\n")
    with (output_dir / "interactive_dev_sources.txt").open("w", encoding="utf-8") as handle:
        for record in interactive_dev_records:
            handle.write(f"{record.src}\n")

    tokenizer_dir = output_dir / "tokenizers"
    src_model_path, src_vocab_path = train_sentencepiece_model(
        texts=[record.src for record in train_records],
        model_prefix=tokenizer_dir / "src_tokenizer",
        vocab_size=spm_vocab_size,
        model_type=spm_model_type,
    )
    tgt_model_path, tgt_vocab_path = train_sentencepiece_model(
        texts=[record.tgt for record in train_records],
        model_prefix=tokenizer_dir / "tgt_tokenizer",
        vocab_size=spm_vocab_size,
        model_type=spm_model_type,
    )

    save_json(
        output_dir / "metadata.json",
        {
            "direction": direction,
            "profile": INTERACTIVE_PROFILE,
            "tokenizer_type": TOKENIZER_SENTENCEPIECE,
            "use_case": USE_CASE_UI,
            "train_size": len(train_records),
            "dev_size": len(dev_records),
            "test_size": len(test_records),
            "interactive_dev_size": len(interactive_dev_records),
            "max_src_len": max_src_len,
            "max_tgt_len": max_tgt_len,
            "seed": seed,
            "interactive_oversample": interactive_oversample,
            "spm_vocab_size": spm_vocab_size,
            "spm_model_type": spm_model_type,
            "src_tokenizer_model": str(src_model_path.relative_to(output_dir)),
            "src_tokenizer_vocab": str(src_vocab_path.relative_to(output_dir)),
            "tgt_tokenizer_model": str(tgt_model_path.relative_to(output_dir)),
            "tgt_tokenizer_vocab": str(tgt_vocab_path.relative_to(output_dir)),
        },
    )


def main() -> None:
    """执行完整数据准备流程。"""
    args = parse_args()
    archive_path = args.cache_dir / DEFAULT_ARCHIVE_NAME
    extraction_dir = args.cache_dir / DEFAULT_EXTRACTION_DIRNAME

    if extraction_dir.exists():
        try:
            verify_extracted_root(extraction_dir)
            print(f"Reusing extracted dataset under {extraction_dir}")
        except Exception:
            download_archive(url=args.archive_url, destination=archive_path, force_download=args.force_download)
            verify_archive(archive_path)
            extract_archive(path=archive_path, output_dir=extraction_dir)
    else:
        download_archive(url=args.archive_url, destination=archive_path, force_download=args.force_download)
        verify_archive(archive_path)
        extract_archive(path=archive_path, output_dir=extraction_dir)

    chinese_train_path = locate_file(extraction_dir, TRAIN_CHINESE_BASENAMES)
    english_train_path = locate_file(extraction_dir, TRAIN_ENGLISH_BASENAMES)
    dev_path = locate_file(extraction_dir, DEV_BASENAME)
    test_source_path = locate_file(extraction_dir, TEST_SOURCE_BASENAME)
    test_reference_path = locate_file(extraction_dir, TEST_REFERENCE_BASENAME)

    train_records = read_parallel_lines(chinese_train_path, english_train_path)
    zh2en_dev_records = parse_official_dev_file(dev_path)
    zh2en_test_records = parse_official_test_files(test_source_path, test_reference_path)

    if len(train_records) <= args.dev_size + args.test_size:
        raise RuntimeError("Training set is too small for the requested en2zh dev/test split sizes.")
    permutation = np.random.default_rng(args.seed).permutation(len(train_records))
    dev_indices = permutation[: args.dev_size]
    test_indices = permutation[args.dev_size : args.dev_size + args.test_size]
    train_indices = permutation[args.dev_size + args.test_size :]

    zh2en_train_records = [train_records[int(index)] for index in train_indices]
    en2zh_train_records = reverse_records([train_records[int(index)] for index in train_indices], prefix="train")
    en2zh_dev_records = reverse_records([train_records[int(index)] for index in dev_indices], prefix="dev")
    en2zh_test_records = reverse_records([train_records[int(index)] for index in test_indices], prefix="test")

    processed_root = args.data_root / "processed"
    if args.data_profile == FORMAL_PROFILE:
        save_formal_direction_dataset(
            output_dir=processed_root / "zh2en",
            direction="zh2en",
            train_records=zh2en_train_records,
            dev_records=zh2en_dev_records,
            test_records=zh2en_test_records,
            max_src_len=args.max_src_len,
            max_tgt_len=args.max_tgt_len,
            min_freq=args.min_freq,
            seed=args.seed,
        )
        save_formal_direction_dataset(
            output_dir=processed_root / "en2zh",
            direction="en2zh",
            train_records=en2zh_train_records,
            dev_records=en2zh_dev_records,
            test_records=en2zh_test_records,
            max_src_len=args.max_src_len,
            max_tgt_len=args.max_tgt_len,
            min_freq=args.min_freq,
            seed=args.seed,
        )
        save_json(
            processed_root / "dataset_summary.json",
            {
                "profile": FORMAL_PROFILE,
                "archive_path": str(archive_path),
                "extraction_dir": str(extraction_dir),
                "seed": args.seed,
                "en2zh_dev_size": args.dev_size,
                "en2zh_test_size": args.test_size,
                "zh2en_train_size": len(zh2en_train_records),
                "zh2en_dev_size": len(zh2en_dev_records),
                "zh2en_test_size": len(zh2en_test_records),
                "en2zh_train_size": len(en2zh_train_records),
                "en2zh_dev_size_actual": len(en2zh_dev_records),
                "en2zh_test_size_actual": len(en2zh_test_records),
                "max_src_len": args.max_src_len,
                "max_tgt_len": args.max_tgt_len,
            },
        )
        print(f"Prepared {FORMAL_PROFILE} dataset under {processed_root}")
        print(f"zh2en train/dev/test: {len(zh2en_train_records)}/{len(zh2en_dev_records)}/{len(zh2en_test_records)}")
        print(f"en2zh train/dev/test: {len(en2zh_train_records)}/{len(en2zh_dev_records)}/{len(en2zh_test_records)}")
        return

    interactive_pairs = parse_interactive_pairs(args.interactive_pairs)
    interactive_train_pairs, interactive_val_pairs = split_interactive_pairs(
        pairs=interactive_pairs,
        seed=args.seed,
        val_size=args.interactive_val_size,
    )

    interactive_root = processed_root / INTERACTIVE_PROFILE

    zh2en_main_train = convert_records_for_interactive(zh2en_train_records, src_language="zh", tgt_language="en", prefix="formal-train")
    zh2en_main_dev = convert_records_for_interactive(zh2en_dev_records, src_language="zh", tgt_language="en", prefix="formal-dev")
    zh2en_main_test = convert_records_for_interactive(zh2en_test_records, src_language="zh", tgt_language="en", prefix="formal-test")
    zh2en_ui_train = build_interactive_pair_records(interactive_train_pairs, direction="zh2en", prefix="ui-train")
    zh2en_ui_dev = build_interactive_pair_records(interactive_val_pairs, direction="zh2en", prefix="ui-dev")

    en2zh_main_train = convert_records_for_interactive(en2zh_train_records, src_language="en", tgt_language="zh", prefix="formal-train")
    en2zh_main_dev = convert_records_for_interactive(en2zh_dev_records, src_language="en", tgt_language="zh", prefix="formal-dev")
    en2zh_main_test = convert_records_for_interactive(en2zh_test_records, src_language="en", tgt_language="zh", prefix="formal-test")
    en2zh_ui_train = build_interactive_pair_records(interactive_train_pairs, direction="en2zh", prefix="ui-train")
    en2zh_ui_dev = build_interactive_pair_records(interactive_val_pairs, direction="en2zh", prefix="ui-dev")

    save_interactive_direction_dataset(
        output_dir=interactive_root / "zh2en",
        direction="zh2en",
        train_records=[*zh2en_main_train, *oversample_records(zh2en_ui_train, factor=args.interactive_oversample, prefix="aug-ui-train")],
        dev_records=zh2en_main_dev,
        test_records=zh2en_main_test,
        interactive_dev_records=zh2en_ui_dev,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        seed=args.seed,
        interactive_oversample=args.interactive_oversample,
        spm_vocab_size=args.spm_vocab_size,
        spm_model_type=args.spm_model_type,
    )
    save_interactive_direction_dataset(
        output_dir=interactive_root / "en2zh",
        direction="en2zh",
        train_records=[*en2zh_main_train, *oversample_records(en2zh_ui_train, factor=args.interactive_oversample, prefix="aug-ui-train")],
        dev_records=en2zh_main_dev,
        test_records=en2zh_main_test,
        interactive_dev_records=en2zh_ui_dev,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        seed=args.seed,
        interactive_oversample=args.interactive_oversample,
        spm_vocab_size=args.spm_vocab_size,
        spm_model_type=args.spm_model_type,
    )
    save_json(
        interactive_root / "dataset_summary.json",
        {
            "profile": INTERACTIVE_PROFILE,
            "archive_path": str(archive_path),
            "extraction_dir": str(extraction_dir),
            "interactive_pairs_path": str(args.interactive_pairs),
            "seed": args.seed,
            "interactive_oversample": args.interactive_oversample,
            "interactive_val_size": args.interactive_val_size,
            "spm_vocab_size": args.spm_vocab_size,
            "spm_model_type": args.spm_model_type,
            "zh2en_main_train_size": len(zh2en_main_train),
            "zh2en_ui_train_size": len(zh2en_ui_train),
            "zh2en_ui_dev_size": len(zh2en_ui_dev),
            "en2zh_main_train_size": len(en2zh_main_train),
            "en2zh_ui_train_size": len(en2zh_ui_train),
            "en2zh_ui_dev_size": len(en2zh_ui_dev),
        },
    )
    print(f"Prepared {INTERACTIVE_PROFILE} dataset under {interactive_root}")
    print(f"zh2en train/dev/test/ui-dev: {len(zh2en_main_train) + len(zh2en_ui_train) * args.interactive_oversample}/{len(zh2en_main_dev)}/{len(zh2en_main_test)}/{len(zh2en_ui_dev)}")
    print(f"en2zh train/dev/test/ui-dev: {len(en2zh_main_train) + len(en2zh_ui_train) * args.interactive_oversample}/{len(en2zh_main_dev)}/{len(en2zh_main_test)}/{len(en2zh_ui_dev)}")


if __name__ == "__main__":
    main()
