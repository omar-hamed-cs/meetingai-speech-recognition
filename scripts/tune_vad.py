#!/usr/bin/env python3
"""Validation-only energy VAD sensitivity tuning CLI (ES2003a-d, ES2011a-d)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from meetingai.config import load_config
from meetingai.evaluation import tune_vad_on_validation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep adaptive energy VAD parameters strictly on the 8 AMI Validation "
            "meetings (ES2003a-d, ES2011a-d) to balance Missed Speech, False Alarm, "
            "and Speech F1 without touching held-out Test data."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (defaults to configs/default.yaml).",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        required=True,
        help="Directory containing AMI `.Mix-Headset.wav` files.",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        required=True,
        help="Directory containing AMI `words/` and `segments/` XML folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for `best_vad_config.json`.",
    )
    parser.add_argument(
        "--meetings",
        nargs="+",
        default=None,
        help="Optional subset of validation meeting IDs (held-out test IDs are rejected).",
    )
    parser.add_argument(
        "--max-false-alarm-rate",
        type=float,
        default=0.15,
        help="Upper bound on frame-level false alarm rate when selecting best F1 (default: 0.15).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of top candidates to display and record (default: 8).",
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
    result = tune_vad_on_validation(
        audio_dir=args.audio_dir,
        annotations_dir=args.annotations_dir,
        output_path=args.output,
        config=cfg,
        meetings=args.meetings,
        max_false_alarm_rate=args.max_false_alarm_rate,
        top_k=args.top_k,
    )

    print(
        f"Validation VAD Tuning ({len(result['validation_meetings'])} meetings, "
        f"{result['candidates_evaluated']} configs, max FA <= {result['max_false_alarm_rate'] * 100:.1f}%):"
    )
    print(result["comparison_table"])
    base = result["baseline_metrics"]
    best = result["best_metrics"]
    print(
        f"\nSelected VAD config saved to: {args.output}\n"
        f"  Missed Speech: {base['missed_speech_rate_pct']:.2f}% -> {best['missed_speech_rate_pct']:.2f}% | "
        f"False Alarm: {base['false_alarm_rate_pct']:.2f}% -> {best['false_alarm_rate_pct']:.2f}% | "
        f"Speech F1: {base['speech_f1_pct']:.2f}% -> {best['speech_f1_pct']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
