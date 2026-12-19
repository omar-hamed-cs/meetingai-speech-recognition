#!/usr/bin/env python3
"""CLI for fair held-out Test ASR + Hungarian Speaker Diarization evaluation (ES2004, ES2014)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from meetingai.config import load_config
from meetingai.evaluation import evaluate_test_suite, load_vad_config_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate baseline vs. fine-tuned Whisper (WER + runtime, no test annotations "
            "as input) and frozen ECAPA-TDNN + K-Means diarization (k=4, Hungarian matching) "
            "on all 8 held-out AMI test meetings (ES2004a-d, ES2014a-d)."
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
        help="Directory containing the held-out `.Mix-Headset.wav` recordings.",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        required=True,
        help="Directory containing AMI `words/` and `segments/` XML folders (evaluation only).",
    )
    parser.add_argument(
        "--finetuned-checkpoint",
        type=str,
        default=None,
        help="Path to fine-tuned `best_model/` directory or HF Hub repo ID.",
    )
    parser.add_argument(
        "--vad-config",
        type=Path,
        default=None,
        help="Optional JSON file (e.g., `best_vad_config.json` from `scripts/tune_vad.py`) overriding `config.vad`.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory to write split_ids.json, evaluation_summary.json, evaluation_report.md, and example_transcripts/.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional per-meeting prediction cache directory for resume safety (defaults to <results-dir>/eval_cache).",
    )
    parser.add_argument(
        "--meetings",
        nargs="+",
        default=None,
        help="Optional subset of test meeting IDs (defaults to all 8 held-out test meetings).",
    )
    parser.add_argument(
        "--skip-diarization",
        action="store_true",
        help="Skip ECAPA + K-Means speaker turn evaluation (ASR WER only).",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore cached per-meeting predictions and recompute from scratch.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional compute device override ('cuda', 'mps', 'cpu').",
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
    if args.vad_config is not None:
        cfg.vad = load_vad_config_json(args.vad_config)
        logging.getLogger(__name__).info(
            "Loaded VADConfig override from %s: %s", args.vad_config, cfg.vad
        )

    summary = evaluate_test_suite(
        audio_dir=args.audio_dir,
        annotations_dir=args.annotations_dir,
        results_dir=args.results_dir,
        config=cfg,
        finetuned_checkpoint=args.finetuned_checkpoint,
        cache_dir=args.cache_dir,
        meetings=args.meetings,
        skip_diarization=args.skip_diarization,
        force_rerun=args.force_rerun,
        device=args.device,
    )

    report_path = args.results_dir / "evaluation_report.md"
    print(report_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
