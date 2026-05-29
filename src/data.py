"""
功能概述：
本文件负责机器翻译数据的词表/Tokenizer 加载、预处理数据读取、编码以及 DataLoader 组织。

输入输出说明：
- 输入：`prepare_data.py` 产出的 JSONL/JSON/Tokenizer 资产，以及训练脚本提供的 batch size、
  最大长度和数据档参数。
- 输出：方向化的 tokenizer、训练/验证/测试记录以及可直接送入模型的数据加载器。
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

import torch
from torch.utils.data import DataLoader, Dataset

from src.constants import (
    BOS_TOKEN,
    EOS_TOKEN,
    FORMAL_PROFILE,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    TOKENIZER_SENTENCEPIECE,
    TOKENIZER_WORD,
    UNK_TOKEN,
    USE_CASE_EXPERIMENT,
)


def tokenize(text: str) -> list[str]:
    """把已经按空格分词的句子切成 token 列表。"""
    text = text.strip()
    if not text:
        return []
    return text.split()


def normalize_text(text: str) -> str:
    """压缩多余空白，保证序列化稳定。"""
    return " ".join(text.strip().split())


class TokenizerLike(Protocol):
    """训练与推理阶段对 tokenizer 的最小能力约束。"""

    tokenizer_type: str

    @property
    def pad_idx(self) -> int:
        ...

    @property
    def bos_idx(self) -> int:
        ...

    @property
    def eos_idx(self) -> int:
        ...

    @property
    def unk_idx(self) -> int:
        ...

    def __len__(self) -> int:
        ...

    def encode(self, text_or_tokens: str | list[str], max_len: int) -> list[int]:
        ...

    def decode(self, token_ids: list[int], stop_at_eos: bool = True, skip_special: bool = True) -> str | list[str]:
        ...


@dataclass
class ParallelRecord:
    """保存一条双语平行样本。"""

    sample_id: str
    src: str
    tgt: str


@dataclass
class Vocabulary:
    """空格切词词表对象，负责 token 与索引之间的转换。"""

    stoi: dict[str, int]
    itos: list[str]
    min_freq: int
    tokenizer_type: str = TOKENIZER_WORD

    @property
    def pad_idx(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def bos_idx(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_idx(self) -> int:
        return self.stoi[EOS_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text_or_tokens: str | list[str], max_len: int) -> list[int]:
        """把 token 序列编码为固定长度以内的整数序列。"""
        tokens = tokenize(text_or_tokens) if isinstance(text_or_tokens, str) else text_or_tokens
        body = tokens[: max_len - 2]
        sequence = [BOS_TOKEN, *body, EOS_TOKEN]
        return [self.stoi.get(token, self.unk_idx) for token in sequence]

    def decode(self, token_ids: list[int], stop_at_eos: bool = True, skip_special: bool = True) -> list[str]:
        """把整数序列还原为 token 列表。"""
        tokens: list[str] = []
        for token_id in token_ids:
            token = self.itos[token_id]
            if stop_at_eos and token == EOS_TOKEN:
                break
            if skip_special and token in SPECIAL_TOKENS:
                continue
            tokens.append(token)
        return tokens

    def to_dict(self) -> dict[str, Any]:
        """序列化词表，便于写入 JSON。"""
        return {
            "stoi": self.stoi,
            "itos": self.itos,
            "min_freq": self.min_freq,
            "tokenizer_type": self.tokenizer_type,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Vocabulary":
        """从 JSON 字典重建词表对象。"""
        return cls(
            stoi={str(key): int(value) for key, value in payload["stoi"].items()},
            itos=[str(token) for token in payload["itos"]],
            min_freq=int(payload["min_freq"]),
            tokenizer_type=str(payload.get("tokenizer_type", TOKENIZER_WORD)),
        )


class SentencePieceTokenizer:
    """基于 SentencePiece 的子词 tokenizer。"""

    tokenizer_type = TOKENIZER_SENTENCEPIECE

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self._processor = self._load_processor(self.model_path)

    @staticmethod
    def _load_processor(model_path: Path):
        try:
            import sentencepiece as spm
        except ImportError as error:  # noqa: BLE001
            raise RuntimeError(
                "sentencepiece is required for the interactive tokenizer path. Install it first."
            ) from error

        processor = spm.SentencePieceProcessor()
        processor.load(str(model_path))
        return processor

    @property
    def pad_idx(self) -> int:
        return int(self._processor.pad_id())

    @property
    def bos_idx(self) -> int:
        return int(self._processor.bos_id())

    @property
    def eos_idx(self) -> int:
        return int(self._processor.eos_id())

    @property
    def unk_idx(self) -> int:
        return int(self._processor.unk_id())

    def __len__(self) -> int:
        return int(self._processor.get_piece_size())

    def encode(self, text_or_tokens: str | list[str], max_len: int) -> list[int]:
        """把原始文本编码为固定长度以内的整数序列。"""
        text = " ".join(text_or_tokens) if isinstance(text_or_tokens, list) else normalize_text(text_or_tokens)
        body_ids = list(self._processor.encode(text, out_type=int))[: max_len - 2]
        return [self.bos_idx, *body_ids, self.eos_idx]

    def decode(self, token_ids: list[int], stop_at_eos: bool = True, skip_special: bool = True) -> str:
        """把整数序列还原为自然文本。"""
        body_ids: list[int] = []
        special_ids = {self.pad_idx, self.bos_idx, self.eos_idx}
        for token_id in token_ids:
            if stop_at_eos and token_id == self.eos_idx:
                break
            if skip_special and token_id in special_ids:
                continue
            body_ids.append(token_id)
        return str(self._processor.decode(body_ids))


@dataclass
class PreparedDataBundle:
    """把方向化数据、tokenizer 和元信息统一打包。"""

    direction: str
    data_dir: Path
    src_vocab: TokenizerLike
    tgt_vocab: TokenizerLike
    train_records: list[ParallelRecord]
    dev_records: list[ParallelRecord]
    test_records: list[ParallelRecord]
    metadata: dict[str, Any]
    interactive_dev_records: list[ParallelRecord] | None = None

    @property
    def max_src_len(self) -> int:
        return int(self.metadata["max_src_len"])

    @property
    def max_tgt_len(self) -> int:
        return int(self.metadata["max_tgt_len"])

    @property
    def profile(self) -> str:
        return str(self.metadata.get("profile", FORMAL_PROFILE))

    @property
    def tokenizer_type(self) -> str:
        return str(self.metadata.get("tokenizer_type", TOKENIZER_WORD))

    @property
    def use_case(self) -> str:
        return str(self.metadata.get("use_case", USE_CASE_EXPERIMENT))


class TranslationDataset(Dataset):
    """把方向化平行语料转换为训练所需的编码样本。"""

    def __init__(
        self,
        records: list[ParallelRecord],
        src_vocab: TokenizerLike,
        tgt_vocab: TokenizerLike,
        max_src_len: int,
        max_tgt_len: int,
    ) -> None:
        self.records = records
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        src_ids = self.src_vocab.encode(record.src, self.max_src_len)
        tgt_ids = self.tgt_vocab.encode(record.tgt, self.max_tgt_len)
        return {
            "sample_id": record.sample_id,
            "src_text": record.src,
            "tgt_text": record.tgt,
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_input_ids": torch.tensor(tgt_ids[:-1], dtype=torch.long),
            "tgt_output_ids": torch.tensor(tgt_ids[1:], dtype=torch.long),
        }


def build_vocabulary(texts: Iterable[str], min_freq: int) -> Vocabulary:
    """根据训练文本构建空格切词词表。"""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))

    ordered_tokens = [
        token
        for token, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        if count >= min_freq
    ]
    itos = [*SPECIAL_TOKENS, *ordered_tokens]
    stoi = {token: index for index, token in enumerate(itos)}
    return Vocabulary(stoi=stoi, itos=itos, min_freq=min_freq)


def write_jsonl(path: str | Path, records: list[ParallelRecord]) -> None:
    """把平行语料记录写为 JSONL 文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = {"id": record.sample_id, "src": record.src, "tgt": record.tgt}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[ParallelRecord]:
    """从 JSONL 文件中读取平行语料记录。"""
    records: list[ParallelRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            records.append(
                ParallelRecord(
                    sample_id=str(payload["id"]),
                    src=str(payload["src"]),
                    tgt=str(payload["tgt"]),
                )
            )
    return records


def resolve_data_dir(data_root: str | Path, direction: str, data_profile: str) -> Path:
    """根据数据档和方向解析预处理目录。"""
    processed_root = Path(data_root) / "processed"
    if data_profile == FORMAL_PROFILE:
        legacy_dir = processed_root / direction
        if legacy_dir.exists():
            return legacy_dir
        return processed_root / FORMAL_PROFILE / direction
    return processed_root / data_profile / direction


def load_tokenizers(data_dir: Path, metadata: dict[str, Any]) -> tuple[TokenizerLike, TokenizerLike]:
    """根据 metadata 中的 tokenizer 类型加载对应资产。"""
    tokenizer_type = str(metadata.get("tokenizer_type", TOKENIZER_WORD))
    if tokenizer_type == TOKENIZER_WORD:
        with (data_dir / "src_vocab.json").open("r", encoding="utf-8") as handle:
            src_vocab = Vocabulary.from_dict(json.load(handle))
        with (data_dir / "tgt_vocab.json").open("r", encoding="utf-8") as handle:
            tgt_vocab = Vocabulary.from_dict(json.load(handle))
        return src_vocab, tgt_vocab

    if tokenizer_type == TOKENIZER_SENTENCEPIECE:
        src_model_path = data_dir / str(metadata["src_tokenizer_model"])
        tgt_model_path = data_dir / str(metadata["tgt_tokenizer_model"])
        return SentencePieceTokenizer(src_model_path), SentencePieceTokenizer(tgt_model_path)

    raise ValueError(f"Unsupported tokenizer type: {tokenizer_type}")


def load_bundle(data_root: str | Path, direction: str, data_profile: str = FORMAL_PROFILE) -> PreparedDataBundle:
    """读取指定方向和数据档的预处理数据与 tokenizer。"""
    data_dir = resolve_data_dir(data_root=data_root, direction=direction, data_profile=data_profile)
    if not data_dir.exists():
        raise FileNotFoundError(f"Prepared dataset directory not found: {data_dir}. Run prepare_data.py first.")

    metadata_path = data_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Required prepared file not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    src_vocab, tgt_vocab = load_tokenizers(data_dir, metadata)

    interactive_dev_path = data_dir / "interactive_dev.jsonl"
    interactive_dev_records = load_jsonl(interactive_dev_path) if interactive_dev_path.exists() else None

    return PreparedDataBundle(
        direction=direction,
        data_dir=data_dir,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        train_records=load_jsonl(data_dir / "train.jsonl"),
        dev_records=load_jsonl(data_dir / "dev.jsonl"),
        test_records=load_jsonl(data_dir / "test.jsonl"),
        metadata=metadata,
        interactive_dev_records=interactive_dev_records,
    )


def collate_translation_batch(batch: list[dict[str, Any]], src_pad_idx: int, tgt_pad_idx: int) -> dict[str, Any]:
    """把不同长度样本补齐并组装成一个 batch。"""
    src_ids = torch.nn.utils.rnn.pad_sequence(
        [item["src_ids"] for item in batch],
        batch_first=True,
        padding_value=src_pad_idx,
    )
    tgt_input_ids = torch.nn.utils.rnn.pad_sequence(
        [item["tgt_input_ids"] for item in batch],
        batch_first=True,
        padding_value=tgt_pad_idx,
    )
    tgt_output_ids = torch.nn.utils.rnn.pad_sequence(
        [item["tgt_output_ids"] for item in batch],
        batch_first=True,
        padding_value=tgt_pad_idx,
    )
    return {
        "sample_ids": [item["sample_id"] for item in batch],
        "src_texts": [item["src_text"] for item in batch],
        "tgt_texts": [item["tgt_text"] for item in batch],
        "src_ids": src_ids,
        "tgt_input_ids": tgt_input_ids,
        "tgt_output_ids": tgt_output_ids,
    }


def create_dataloaders(
    data_root: str | Path,
    direction: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    data_profile: str = FORMAL_PROFILE,
) -> tuple[DataLoader, DataLoader, DataLoader, PreparedDataBundle]:
    """创建训练、验证和测试 DataLoader。"""
    bundle = load_bundle(data_root=data_root, direction=direction, data_profile=data_profile)
    train_dataset = TranslationDataset(
        records=bundle.train_records,
        src_vocab=bundle.src_vocab,
        tgt_vocab=bundle.tgt_vocab,
        max_src_len=bundle.max_src_len,
        max_tgt_len=bundle.max_tgt_len,
    )
    dev_dataset = TranslationDataset(
        records=bundle.dev_records,
        src_vocab=bundle.src_vocab,
        tgt_vocab=bundle.tgt_vocab,
        max_src_len=bundle.max_src_len,
        max_tgt_len=bundle.max_tgt_len,
    )
    test_dataset = TranslationDataset(
        records=bundle.test_records,
        src_vocab=bundle.src_vocab,
        tgt_vocab=bundle.tgt_vocab,
        max_src_len=bundle.max_src_len,
        max_tgt_len=bundle.max_tgt_len,
    )

    pin_memory = device.type == "cuda"
    collate_fn = lambda batch: collate_translation_batch(
        batch,
        src_pad_idx=bundle.src_vocab.pad_idx,
        tgt_pad_idx=bundle.tgt_vocab.pad_idx,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    return train_loader, dev_loader, test_loader, bundle
