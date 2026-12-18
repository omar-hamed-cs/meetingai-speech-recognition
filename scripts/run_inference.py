#!/usr/bin/env python3
"""Thin CLI for running MeetingAI inference on any WAV/MP3 recording."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from meetingai.config import load_config
from meetingai.pipeline import process_meeting


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MeetingAI ASR + Speaker Diarization + Alignment on a WAV/MP3 recording."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Path to input WAV or MP3 recording.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=2,
        choices=(2, 3, 4),
        help="Expected number of speakers (2-4).",
    )
    parser.add_argument(
        "--mode",
        default="baseline",
        choices=("baseline", "finetuned", "multilingual"),
        help="ASR mode: baseline (whisper-small.en), finetuned (AMI checkpoint), or multilingual (Sec. 8 bonus).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Local checkpoint path or Hugging Face Hub repo ID (required for --mode finetuned).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (defaults to configs/default.yaml).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional compute device override ('cuda', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--output-txt",
        type=Path,
        default=None,
        help="Optional output path for formatted TXT transcript.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for structured JSON output.",
    )
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="Skip computing visualization features (waveform/spectrogram/MFCC).",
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
    result = process_meeting(
        audio_source=args.audio,
        num_speakers=args.num_speakers,
        model_mode=args.mode,
        finetuned_checkpoint=args.checkpoint,
        extract_features=not args.no_features,
        config=cfg,
        device=args.device,
    )

    if result.status == "error":
        print(f"ERROR: {result.error_message}", file=sys.stderr)
        return 1

    txt = result.export_txt(args.output_txt)
    if args.output_json is not None:
        result.export_json(args.output_json)

    print(f"Status: {result.status} | Runtime: {result.metadata.get('processing_time_sec')}s")
    for w in result.warnings:
        print(f"Warning: {w}")
    if txt:
        print("\n" + txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
