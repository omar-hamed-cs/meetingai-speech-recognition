#!/usr/bin/env python3
"""CLI for fine-tuning `openai/whisper-small.en` on AMI Edinburgh meetings (Colab A100)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from meetingai.config import load_config
from meetingai.finetune import train_whisper_on_ami


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune openai/whisper-small.en on AMI train/val manifests "
            "(bf16 full fine-tuning by default, optional --use-lora)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (defaults to configs/default.yaml).",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        required=True,
        help="Path to Phase 1 train.json manifest.",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        required=True,
        help="Path to Phase 1 val.json manifest.",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Local NVMe directory containing `.Mix-Headset.wav` files (overrides manifest audio_path).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Checkpoint and best_model/ output directory (persist on Google Drive).",
    )
    parser.add_argument(
        "--use-lora",
        action="store_true",
        help="Use PEFT LoRA instead of full fine-tuning.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=None,
        help="Number of training epochs (e.g., 1-3; defaults to config).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Peak learning rate (default 1e-5 from config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Per-device train batch size (default 16 from config).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Gradient accumulation steps (default 2 -> effective batch size 32).",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Evaluation/checkpoint interval in steps (default: every 0.5 epoch).",
    )
    parser.add_argument(
        "--save-dtype",
        default=None,
        choices=("bf16", "fp16", "fp32"),
        help="Weight dtype for saved best_model/ safetensors (default bf16).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default="auto",
        help="'auto' (resume latest checkpoint-* if present), explicit path, or 'none'.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="PyTorch DataLoader worker count.",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap on training clips (smoke testing only).",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=None,
        help="Optional cap on validation clips (smoke testing only).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    cfg = load_config(args.config)
    resume = None if args.resume_from_checkpoint.lower() == "none" else args.resume_from_checkpoint

    summary = train_whisper_on_ami(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        output_dir=args.output_dir,
        config=cfg,
        audio_dir=args.audio_dir,
        use_lora=True if args.use_lora else None,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        eval_steps=args.eval_steps,
        save_dtype=args.save_dtype,
        resume_from_checkpoint=resume,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        dataloader_num_workers=args.num_workers,
    )
    print(json.dumps(summary["training_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
