"""
功能概述：
本文件负责 Transformer 机器翻译模型的训练、断点恢复、验证、测试与结果落盘。

输入输出说明：
- 输入：预处理后的方向化数据、训练超参数、checkpoint 路径和设备偏好。
- 输出：`outputs/run*/` 下的 checkpoint、训练指标、评测结果、预测文本与训练曲线。
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import optim
from tqdm.auto import tqdm

from src.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BEAM_SIZE,
    DEFAULT_D_MODEL,
    DEFAULT_DIM_FEEDFORWARD,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LABEL_SMOOTHING,
    DEFAULT_LENGTH_PENALTY,
    DEFAULT_NHEAD,
    DEFAULT_NUM_DECODER_LAYERS,
    DEFAULT_NUM_ENCODER_LAYERS,
    DEFAULT_PATIENCE,
    DEFAULT_SEED,
    FORMAL_PROFILE,
    DEFAULT_WARMUP_STEPS,
)
from src.data import PreparedDataBundle, create_dataloaders, load_bundle
from src.inference import build_sample_translations, translate_records
from src.model import TransformerConfig, Seq2SeqTransformer, build_model_from_config, build_padding_masks
from src.utils import (
    configure_logger,
    count_parameters,
    elapsed_seconds,
    format_seconds,
    plot_training_curves,
    save_checkpoint,
    save_json,
    save_lines,
    select_device,
    serialize_args,
    set_seed,
    start_timer,
)


def parse_args() -> argparse.Namespace:
    """解析训练与评测所需命令行参数。"""
    parser = argparse.ArgumentParser(description="Train a Transformer machine translation model.")
    parser.add_argument("--direction", choices=("zh2en", "en2zh"), required=True, help="Translation direction.")
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Prepared data root.")
    parser.add_argument(
        "--data-profile",
        choices=("formal", "interactive"),
        default=FORMAL_PROFILE,
        help="Prepared data profile.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/run1"), help="Run output directory.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path used to resume training.")
    parser.add_argument("--eval-only", action="store_true", help="Only run evaluation with a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path used for evaluation.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Mini-batch size.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Execution device.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL, help="Transformer hidden size.")
    parser.add_argument("--nhead", type=int, default=DEFAULT_NHEAD, help="Number of attention heads.")
    parser.add_argument(
        "--num-encoder-layers",
        type=int,
        default=DEFAULT_NUM_ENCODER_LAYERS,
        help="Number of encoder layers.",
    )
    parser.add_argument(
        "--num-decoder-layers",
        type=int,
        default=DEFAULT_NUM_DECODER_LAYERS,
        help="Number of decoder layers.",
    )
    parser.add_argument(
        "--dim-feedforward",
        type=int,
        default=DEFAULT_DIM_FEEDFORWARD,
        help="Feed-forward hidden size.",
    )
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT, help="Dropout ratio.")
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS, help="Noam warmup steps.")
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=DEFAULT_LABEL_SMOOTHING,
        help="Label smoothing factor.",
    )
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP, help="Gradient clipping norm.")
    parser.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE, help="Beam size for decoding.")
    parser.add_argument(
        "--length-penalty",
        type=float,
        default=DEFAULT_LENGTH_PENALTY,
        help="Beam search length penalty.",
    )
    parser.add_argument("--max-len", type=int, default=80, help="Maximum generation length during decoding.")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Early stopping patience.")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Optional cap on train batches per epoch, mainly used for smoke tests. 0 disables the cap.",
    )
    parser.add_argument(
        "--max-eval-records",
        type=int,
        default=0,
        help="Optional cap on dev/test records used for BLEU evaluation, mainly used for smoke tests. 0 disables the cap.",
    )
    return parser.parse_args()


class NoamScheduler:
    """实现论文中常用的 Noam 学习率调度。"""

    def __init__(self, optimizer: optim.Optimizer, model_size: int, warmup_steps: int) -> None:
        self.optimizer = optimizer
        self.model_size = model_size
        self.warmup_steps = warmup_steps
        self.step_num = 0
        self.current_lr = 0.0

    def state_dict(self) -> dict[str, Any]:
        return {
            "model_size": self.model_size,
            "warmup_steps": self.warmup_steps,
            "step_num": self.step_num,
            "current_lr": self.current_lr,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.step_num = int(state_dict["step_num"])
        self.current_lr = float(state_dict["current_lr"])
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = self.current_lr

    def step(self) -> float:
        self.step_num += 1
        step = max(self.step_num, 1)
        self.current_lr = (self.model_size ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = self.current_lr
        return self.current_lr


def compute_loss_and_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_idx: int,
    label_smoothing: float,
) -> tuple[torch.Tensor, int, int]:
    """计算带标签平滑的 token 级损失与准确率统计。"""
    vocab_size = logits.size(-1)
    log_probs = F.log_softmax(logits, dim=-1)
    flat_log_probs = log_probs.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)

    mask = flat_targets.ne(pad_idx)
    valid_log_probs = flat_log_probs[mask]
    valid_targets = flat_targets[mask]
    valid_tokens = int(mask.sum().item())
    if valid_tokens == 0:
        return logits.new_tensor(0.0), 0, 0

    nll = -valid_log_probs.gather(dim=-1, index=valid_targets.unsqueeze(-1)).squeeze(-1)
    smooth = -valid_log_probs.mean(dim=-1)
    loss = ((1.0 - label_smoothing) * nll + label_smoothing * smooth).sum()

    predictions = valid_log_probs.argmax(dim=-1)
    correct_tokens = int(predictions.eq(valid_targets).sum().item())
    return loss, valid_tokens, correct_tokens


def build_model(args: argparse.Namespace, bundle: PreparedDataBundle) -> Seq2SeqTransformer:
    """根据命令行参数与词表大小创建模型。"""
    config = TransformerConfig(
        src_vocab_size=len(bundle.src_vocab),
        tgt_vocab_size=len(bundle.tgt_vocab),
        src_pad_idx=bundle.src_vocab.pad_idx,
        tgt_pad_idx=bundle.tgt_vocab.pad_idx,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    )
    return Seq2SeqTransformer(config)


def train_one_epoch(
    model: Seq2SeqTransformer,
    loader: torch.utils.data.DataLoader,
    optimizer: optim.Optimizer,
    scheduler: NoamScheduler,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    label_smoothing: float,
    grad_clip: float,
    epoch: int,
    total_epochs: int,
    max_batches: int,
) -> tuple[float, float]:
    """执行一个训练 epoch，并返回平均 loss 与 token accuracy。"""
    model.train()
    running_loss = 0.0
    running_tokens = 0
    running_correct = 0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False)
    use_amp = device.type == "cuda"

    for batch_index, batch in enumerate(progress, start=1):
        src = batch["src_ids"].to(device, non_blocking=True)
        tgt_input = batch["tgt_input_ids"].to(device, non_blocking=True)
        tgt_output = batch["tgt_output_ids"].to(device, non_blocking=True)
        src_padding_mask, tgt_padding_mask = build_padding_masks(
            src_tokens=src,
            tgt_tokens=tgt_input,
            src_pad_idx=model.src_pad_idx,
            tgt_pad_idx=model.tgt_pad_idx,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(src, tgt_input, src_padding_mask, tgt_padding_mask)
            loss, valid_tokens, correct_tokens = compute_loss_and_accuracy(
                logits=logits,
                targets=tgt_output,
                pad_idx=model.tgt_pad_idx,
                label_smoothing=label_smoothing,
            )
            normalized_loss = loss / max(valid_tokens, 1)

        scaler.scale(normalized_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += float(loss.item())
        running_tokens += valid_tokens
        running_correct += correct_tokens
        average_loss = running_loss / max(running_tokens, 1)
        average_accuracy = running_correct / max(running_tokens, 1)
        progress.set_postfix(loss=f"{average_loss:.4f}", token_acc=f"{average_accuracy:.4f}", lr=f"{scheduler.current_lr:.6f}")

        if max_batches > 0 and batch_index >= max_batches:
            break

    return running_loss / max(running_tokens, 1), running_correct / max(running_tokens, 1)


@torch.no_grad()
def evaluate_loss(
    model: Seq2SeqTransformer,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    label_smoothing: float,
) -> tuple[float, float]:
    """在验证或测试集上计算平均 loss 与 token accuracy。"""
    model.eval()
    running_loss = 0.0
    running_tokens = 0
    running_correct = 0
    progress = tqdm(loader, desc="[eval-loss]", leave=False)
    use_amp = device.type == "cuda"

    for batch in progress:
        src = batch["src_ids"].to(device, non_blocking=True)
        tgt_input = batch["tgt_input_ids"].to(device, non_blocking=True)
        tgt_output = batch["tgt_output_ids"].to(device, non_blocking=True)
        src_padding_mask, tgt_padding_mask = build_padding_masks(
            src_tokens=src,
            tgt_tokens=tgt_input,
            src_pad_idx=model.src_pad_idx,
            tgt_pad_idx=model.tgt_pad_idx,
        )
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(src, tgt_input, src_padding_mask, tgt_padding_mask)
            loss, valid_tokens, correct_tokens = compute_loss_and_accuracy(
                logits=logits,
                targets=tgt_output,
                pad_idx=model.tgt_pad_idx,
                label_smoothing=label_smoothing,
            )

        running_loss += float(loss.item())
        running_tokens += valid_tokens
        running_correct += correct_tokens

    return running_loss / max(running_tokens, 1), running_correct / max(running_tokens, 1)


def evaluate_and_save_outputs(
    model: Seq2SeqTransformer,
    bundle: PreparedDataBundle,
    device: torch.device,
    output_dir: Path,
    beam_size: int,
    length_penalty: float,
    max_len: int,
    checkpoint_path: Path,
    dev_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    label_smoothing: float,
    max_eval_records: int,
) -> dict[str, Any]:
    """在 dev/test 集上做完整评测，并把预测文本与样例写入磁盘。"""
    dev_loss, dev_acc = evaluate_loss(model=model, loader=dev_loader, device=device, label_smoothing=label_smoothing)
    test_loss, test_acc = evaluate_loss(model=model, loader=test_loader, device=device, label_smoothing=label_smoothing)

    dev_records = bundle.dev_records[:max_eval_records] if max_eval_records > 0 else bundle.dev_records
    test_records = bundle.test_records[:max_eval_records] if max_eval_records > 0 else bundle.test_records

    dev_result = translate_records(
        model=model,
        bundle=bundle,
        records=dev_records,
        device=device,
        beam_size=beam_size,
        length_penalty=length_penalty,
        max_len=max_len,
    )
    test_result = translate_records(
        model=model,
        bundle=bundle,
        records=test_records,
        device=device,
        beam_size=beam_size,
        length_penalty=length_penalty,
        max_len=max_len,
    )

    save_lines(output_dir / "dev_predictions.txt", dev_result.predictions)
    save_lines(output_dir / "test_predictions.txt", test_result.predictions)
    sample_translations = build_sample_translations(test_records, test_result.predictions, limit=10)
    save_json(output_dir / "sample_translations.json", sample_translations)

    interactive_dev_metrics: dict[str, Any] | None = None
    if bundle.interactive_dev_records:
        interactive_dev_records = bundle.interactive_dev_records[:max_eval_records] if max_eval_records > 0 else bundle.interactive_dev_records
        interactive_dev_result = translate_records(
            model=model,
            bundle=bundle,
            records=interactive_dev_records,
            device=device,
            beam_size=beam_size,
            length_penalty=length_penalty,
            max_len=max_len,
        )
        save_lines(output_dir / "interactive_dev_predictions.txt", interactive_dev_result.predictions)
        save_json(
            output_dir / "interactive_dev_samples.json",
            build_sample_translations(interactive_dev_records, interactive_dev_result.predictions, limit=10),
        )
        interactive_dev_metrics = {
            "bleu": interactive_dev_result.bleu,
            "size": len(interactive_dev_records),
            "predictions_file": "interactive_dev_predictions.txt",
            "samples_file": "interactive_dev_samples.json",
        }

    eval_metrics = {
        "direction": bundle.direction,
        "profile": bundle.profile,
        "tokenizer_type": bundle.tokenizer_type,
        "use_case": bundle.use_case,
        "checkpoint": str(checkpoint_path),
        "dev": {
            "loss": dev_loss,
            "token_accuracy": dev_acc,
            "bleu": dev_result.bleu,
            "size": len(dev_records),
        },
        "test": {
            "loss": test_loss,
            "token_accuracy": test_acc,
            "bleu": test_result.bleu,
            "size": len(test_records),
        },
        "sample_translation_file": "sample_translations.json",
    }
    if interactive_dev_metrics is not None:
        eval_metrics["interactive_dev"] = interactive_dev_metrics
    save_json(output_dir / "eval_metrics.json", eval_metrics)
    return eval_metrics


def load_checkpoint_for_eval(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[Seq2SeqTransformer, dict[str, Any]]:
    """从 checkpoint 中恢复模型，用于评测或续训。"""
    payload = torch.load(checkpoint_path, map_location=device)
    model = build_model_from_config(payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model, payload


def main() -> None:
    """组织完整训练、恢复或评测流程。"""
    args = parse_args()
    set_seed(args.seed)
    device = select_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(args.output_dir)
    logger.info("Resolved device: %s", device)
    logger.info("Arguments: %s", serialize_args(args))

    resolved_data_profile = args.data_profile
    profile_source_checkpoint = args.checkpoint or args.resume
    if profile_source_checkpoint is not None and Path(profile_source_checkpoint).exists():
        checkpoint_profile_payload = torch.load(profile_source_checkpoint, map_location="cpu")
        resolved_data_profile = str(
            checkpoint_profile_payload.get(
                "profile",
                checkpoint_profile_payload.get("args", {}).get("data_profile", resolved_data_profile),
            )
        )

    train_loader, dev_loader, test_loader, bundle = create_dataloaders(
        data_root=args.data_root,
        direction=args.direction,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        data_profile=resolved_data_profile,
    )

    if args.eval_only:
        checkpoint_path = args.checkpoint or args.resume
        if checkpoint_path is None:
            raise ValueError("`--eval-only` requires `--checkpoint` or `--resume`.")
        model, checkpoint_payload = load_checkpoint_for_eval(checkpoint_path=checkpoint_path, device=device)
        logger.info("Loaded checkpoint for evaluation: %s", checkpoint_path)
        eval_metrics = evaluate_and_save_outputs(
            model=model,
            bundle=bundle,
            device=device,
            output_dir=args.output_dir,
            beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            max_len=args.max_len,
            checkpoint_path=checkpoint_path,
            dev_loader=dev_loader,
            test_loader=test_loader,
            label_smoothing=args.label_smoothing,
            max_eval_records=args.max_eval_records,
        )
        logger.info("Eval complete | dev_bleu=%.2f | test_bleu=%.2f", eval_metrics["dev"]["bleu"], eval_metrics["test"]["bleu"])
        return

    model = build_model(args=args, bundle=bundle).to(device)
    optimizer = optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9, lr=0.0)
    scheduler = NoamScheduler(optimizer=optimizer, model_size=args.d_model, warmup_steps=args.warmup_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    start_epoch = 1
    best_dev_bleu = float("-inf")
    best_epoch = 0
    patience_counter = 0

    if args.resume is not None:
        payload = torch.load(args.resume, map_location=device)
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("scaler_state_dict") and device.type == "cuda":
            scaler.load_state_dict(payload["scaler_state_dict"])
        history = payload.get("history", [])
        start_epoch = int(payload["epoch"]) + 1
        best_dev_bleu = float(payload.get("best_dev_bleu", best_dev_bleu))
        best_epoch = int(payload.get("best_epoch", best_epoch))
        patience_counter = int(payload.get("patience_counter", patience_counter))
        logger.info("Resumed training from %s at epoch %d", args.resume, start_epoch)

    logger.info(
        "Loaded bundle | direction=%s | train=%d | dev=%d | test=%d | src_vocab=%d | tgt_vocab=%d",
        bundle.direction,
        len(bundle.train_records),
        len(bundle.dev_records),
        len(bundle.test_records),
        len(bundle.src_vocab),
        len(bundle.tgt_vocab),
    )
    logger.info("Trainable parameters: %d", count_parameters(model))

    total_timer = start_timer()
    selection_metric_name = "interactive_dev_bleu" if bundle.interactive_dev_records else "dev_bleu"

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_timer = start_timer()
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            label_smoothing=args.label_smoothing,
            grad_clip=args.grad_clip,
            epoch=epoch,
            total_epochs=args.epochs,
            max_batches=args.max_train_batches,
        )
        dev_loss, dev_acc = evaluate_loss(
            model=model,
            loader=dev_loader,
            device=device,
            label_smoothing=args.label_smoothing,
        )
        dev_records = bundle.dev_records[: args.max_eval_records] if args.max_eval_records > 0 else bundle.dev_records
        dev_result = translate_records(
            model=model,
            bundle=bundle,
            records=dev_records,
            device=device,
            beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            max_len=args.max_len,
        )
        interactive_dev_result = None
        if bundle.interactive_dev_records:
            interactive_dev_records = bundle.interactive_dev_records[: args.max_eval_records] if args.max_eval_records > 0 else bundle.interactive_dev_records
            interactive_dev_result = translate_records(
                model=model,
                bundle=bundle,
                records=interactive_dev_records,
                device=device,
                beam_size=args.beam_size,
                length_penalty=args.length_penalty,
                max_len=args.max_len,
            )

        selection_dev_bleu = interactive_dev_result.bleu if interactive_dev_result is not None else dev_result.bleu

        epoch_metrics = {
            "epoch": epoch,
            "lr": scheduler.current_lr,
            "train_loss": train_loss,
            "train_token_accuracy": train_acc,
            "dev_loss": dev_loss,
            "dev_token_accuracy": dev_acc,
            "dev_bleu": dev_result.bleu,
            "selection_dev_bleu": selection_dev_bleu,
            "epoch_seconds": elapsed_seconds(epoch_timer),
        }
        if interactive_dev_result is not None:
            epoch_metrics["interactive_dev_bleu"] = interactive_dev_result.bleu
        history.append(epoch_metrics)
        if interactive_dev_result is not None:
            logger.info(
                "Epoch %d/%d | lr=%.6f | train_loss=%.4f | train_acc=%.2f%% | dev_loss=%.4f | dev_acc=%.2f%% | dev_bleu=%.2f | interactive_dev_bleu=%.2f | time=%s",
                epoch,
                args.epochs,
                scheduler.current_lr,
                train_loss,
                train_acc * 100.0,
                dev_loss,
                dev_acc * 100.0,
                dev_result.bleu,
                interactive_dev_result.bleu,
                format_seconds(epoch_metrics["epoch_seconds"]),
            )
        else:
            logger.info(
                "Epoch %d/%d | lr=%.6f | train_loss=%.4f | train_acc=%.2f%% | dev_loss=%.4f | dev_acc=%.2f%% | dev_bleu=%.2f | time=%s",
                epoch,
                args.epochs,
                scheduler.current_lr,
                train_loss,
                train_acc * 100.0,
                dev_loss,
                dev_acc * 100.0,
                dev_result.bleu,
                format_seconds(epoch_metrics["epoch_seconds"]),
            )

        checkpoint_payload = {
            "epoch": epoch,
            "args": serialize_args(args),
            "profile": bundle.profile,
            "tokenizer_type": bundle.tokenizer_type,
            "use_case": bundle.use_case,
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if device.type == "cuda" else None,
            "history": history,
            "best_dev_bleu": best_dev_bleu,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
        }
        save_checkpoint(args.output_dir / "last.pt", checkpoint_payload)

        if selection_dev_bleu > best_dev_bleu:
            best_dev_bleu = selection_dev_bleu
            best_epoch = epoch
            patience_counter = 0
            checkpoint_payload["best_dev_bleu"] = best_dev_bleu
            checkpoint_payload["best_epoch"] = best_epoch
            checkpoint_payload["patience_counter"] = patience_counter
            save_checkpoint(args.output_dir / "best.pt", checkpoint_payload)
            logger.info("Updated best checkpoint at epoch %d with %s %.2f", epoch, selection_metric_name, best_dev_bleu)
        else:
            patience_counter += 1

        metrics_payload = {
            "direction": bundle.direction,
            "profile": bundle.profile,
            "tokenizer_type": bundle.tokenizer_type,
            "use_case": bundle.use_case,
            "args": serialize_args(args),
            "model_config": model.config.to_dict(),
            "dataset": {
                "train_size": len(bundle.train_records),
                "dev_size": len(bundle.dev_records),
                "test_size": len(bundle.test_records),
                "src_vocab_size": len(bundle.src_vocab),
                "tgt_vocab_size": len(bundle.tgt_vocab),
            },
            "history": history,
            "best_epoch": best_epoch,
            "best_checkpoint": str(args.output_dir / "best.pt"),
            "best_dev_bleu": best_dev_bleu,
            "selection_metric_name": selection_metric_name,
            "elapsed_seconds": elapsed_seconds(total_timer),
        }
        if bundle.interactive_dev_records:
            metrics_payload["dataset"]["interactive_dev_size"] = len(bundle.interactive_dev_records)
        generated_plot_files = plot_training_curves(metrics_payload, args.output_dir)
        metrics_payload["generated_plots"] = generated_plot_files
        save_json(args.output_dir / "metrics.json", metrics_payload)

        if patience_counter >= args.patience:
            logger.info("Early stopping triggered after %d epochs without dev BLEU improvement.", patience_counter)
            break

    best_checkpoint_path = args.output_dir / "best.pt"
    best_model, _ = load_checkpoint_for_eval(best_checkpoint_path, device=device)
    eval_metrics = evaluate_and_save_outputs(
        model=best_model,
        bundle=bundle,
        device=device,
        output_dir=args.output_dir,
        beam_size=args.beam_size,
        length_penalty=args.length_penalty,
        max_len=args.max_len,
        checkpoint_path=best_checkpoint_path,
        dev_loader=dev_loader,
        test_loader=test_loader,
        label_smoothing=args.label_smoothing,
        max_eval_records=args.max_eval_records,
    )

    metrics_payload = {
        "direction": bundle.direction,
        "profile": bundle.profile,
        "tokenizer_type": bundle.tokenizer_type,
        "use_case": bundle.use_case,
        "args": serialize_args(args),
        "model_config": best_model.config.to_dict(),
        "dataset": {
            "train_size": len(bundle.train_records),
            "dev_size": len(bundle.dev_records),
            "test_size": len(bundle.test_records),
            "src_vocab_size": len(bundle.src_vocab),
            "tgt_vocab_size": len(bundle.tgt_vocab),
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_checkpoint": str(best_checkpoint_path),
        "best_dev_bleu": best_dev_bleu,
        "selection_metric_name": selection_metric_name,
        "final_eval": eval_metrics,
        "elapsed_seconds": elapsed_seconds(total_timer),
    }
    if bundle.interactive_dev_records:
        metrics_payload["dataset"]["interactive_dev_size"] = len(bundle.interactive_dev_records)
    metrics_payload["generated_plots"] = plot_training_curves(metrics_payload, args.output_dir)
    save_json(args.output_dir / "metrics.json", metrics_payload)

    logger.info(
        "Training complete | best_epoch=%d | best_dev_bleu=%.2f | final_test_bleu=%.2f | total_time=%s",
        best_epoch,
        best_dev_bleu,
        eval_metrics["test"]["bleu"],
        format_seconds(metrics_payload["elapsed_seconds"]),
    )


if __name__ == "__main__":
    main()
