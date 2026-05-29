"""
功能概述：
本文件定义基于 `nn.Transformer` 的标准 encoder-decoder 神经机器翻译模型。

输入输出说明：
- 输入：batch-first 的源语言 token 张量、目标语言输入张量及对应 padding mask。
- 输出：形状为 `[batch, tgt_seq_len, vocab_size]` 的预测 logits，供训练损失或解码使用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """实现论文中的正弦位置编码。"""

    def __init__(self, d_model: int, dropout: float, max_len: int = 2048) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        positional_encoding = torch.zeros(max_len, d_model, dtype=torch.float32)
        positional_encoding[:, 0::2] = torch.sin(positions * div_term)
        positional_encoding[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("positional_encoding", positional_encoding.unsqueeze(1), persistent=False)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        为 `[seq_len, batch, hidden]` 的嵌入张量加入位置编码。
        """
        sequence_length = embeddings.size(0)
        return self.dropout(embeddings + self.positional_encoding[:sequence_length])


class TokenEmbedding(nn.Module):
    """把 token 索引映射到嵌入空间，并乘上 `sqrt(d_model)`。"""

    def __init__(self, vocab_size: int, d_model: int, padding_idx: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.scale = math.sqrt(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embedding(tokens) * self.scale


@dataclass
class TransformerConfig:
    """模型结构配置。"""
    src_vocab_size: int
    tgt_vocab_size: int
    src_pad_idx: int
    tgt_pad_idx: int
    d_model: int
    nhead: int
    num_encoder_layers: int
    num_decoder_layers: int
    dim_feedforward: int
    dropout: float

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class Seq2SeqTransformer(nn.Module):
    """封装标准 Transformer 编解码结构。"""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.src_pad_idx = config.src_pad_idx
        self.tgt_pad_idx = config.tgt_pad_idx

        self.src_token_embedding = TokenEmbedding(config.src_vocab_size, config.d_model, config.src_pad_idx)
        self.tgt_token_embedding = TokenEmbedding(config.tgt_vocab_size, config.d_model, config.tgt_pad_idx)
        self.positional_encoding = PositionalEncoding(config.d_model, config.dropout)
        self.transformer = nn.Transformer(
            d_model=config.d_model,
            nhead=config.nhead,
            num_encoder_layers=config.num_encoder_layers,
            num_decoder_layers=config.num_decoder_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
        )
        self.generator = nn.Linear(config.d_model, config.tgt_vocab_size)

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_input_tokens: torch.Tensor,
        src_padding_mask: torch.Tensor,
        tgt_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """执行一次完整前向传播。"""
        tgt_mask = generate_square_subsequent_mask(tgt_input_tokens.size(1), device=src_tokens.device)
        memory = self.encode(src_tokens, src_padding_mask)
        outputs = self.decode(
            tgt_tokens=tgt_input_tokens,
            memory=memory,
            tgt_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
            tgt_mask=tgt_mask,
        )
        return outputs

    def encode(self, src_tokens: torch.Tensor, src_padding_mask: torch.Tensor) -> torch.Tensor:
        """编码源语言序列。"""
        src_embeddings = self.positional_encoding(self.src_token_embedding(src_tokens).transpose(0, 1))
        return self.transformer.encoder(src_embeddings, src_key_padding_mask=src_padding_mask)

    def decode(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
        tgt_padding_mask: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """给定编码器记忆和目标前缀，生成目标侧 logits。"""
        if tgt_mask is None:
            tgt_mask = generate_square_subsequent_mask(tgt_tokens.size(1), device=tgt_tokens.device)
        tgt_embeddings = self.positional_encoding(self.tgt_token_embedding(tgt_tokens).transpose(0, 1))
        outputs = self.transformer.decoder(
            tgt=tgt_embeddings,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.generator(outputs.transpose(0, 1))


def generate_square_subsequent_mask(size: int, device: torch.device | str) -> torch.Tensor:
    """生成标准自回归上三角 mask。"""
    mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
    return mask


def build_padding_masks(
    src_tokens: torch.Tensor,
    tgt_tokens: torch.Tensor,
    src_pad_idx: int,
    tgt_pad_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """根据补齐符号位置生成源/目标 padding mask。"""
    return src_tokens.eq(src_pad_idx), tgt_tokens.eq(tgt_pad_idx)


def build_model_from_config(config_dict: dict[str, Any]) -> Seq2SeqTransformer:
    """从 checkpoint 中保存的配置字典重建模型。"""
    return Seq2SeqTransformer(TransformerConfig(**config_dict))

