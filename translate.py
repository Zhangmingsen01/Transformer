"""
功能概述：
本文件用于加载训练好的 Transformer checkpoint，对输入文件中的源语言句子做批量翻译。

输入输出说明：
- 输入：方向、checkpoint、输入文本文件、beam search 参数和数据根目录。
- 输出：预测译文文本文件。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import load_bundle
from src.inference import beam_search_decode
from src.model import build_model_from_config
from src.utils import save_lines, select_device
import torch


def parse_args() -> argparse.Namespace:
    """解析推理命令行参数。"""
    parser = argparse.ArgumentParser(description="Translate tokenized sentences with a trained Transformer model.")
    parser.add_argument("--direction", choices=("zh2en", "en2zh"), required=True, help="Translation direction.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint path.")
    parser.add_argument("--input-file", type=Path, required=True, help="Tokenized source text file.")
    parser.add_argument("--output-file", type=Path, required=True, help="Prediction output file.")
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Prepared data root.")
    parser.add_argument("--beam-size", type=int, default=4, help="Beam size for decoding.")
    parser.add_argument("--length-penalty", type=float, default=0.6, help="Beam search length penalty.")
    parser.add_argument("--max-len", type=int, default=80, help="Maximum generation length.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Execution device.")
    return parser.parse_args()


def main() -> None:
    """执行批量翻译流程。"""
    args = parse_args()
    device = select_device(args.device)
    payload = torch.load(args.checkpoint, map_location=device)
    checkpoint_profile = str(payload.get("profile", payload.get("args", {}).get("data_profile", "formal")))
    bundle = load_bundle(args.data_root, args.direction, data_profile=checkpoint_profile)
    model = build_model_from_config(payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    with args.input_file.open("r", encoding="utf-8") as handle:
        source_lines = [line.strip() for line in handle if line.strip()]

    predictions = [
        beam_search_decode(
            model=model,
            bundle=bundle,
            source_text=line,
            device=device,
            beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            max_len=args.max_len,
        )
        for line in source_lines
    ]
    save_lines(args.output_file, predictions)
    print(f"Saved {len(predictions)} translations to {args.output_file}")


if __name__ == "__main__":
    main()
