#!/usr/bin/env python3
"""CLI for downloading AMI Edinburgh Scenario meetings and building train/val/test manifests.

Intended for GPU/cloud execution (e.g., Google Colab with persistent Drive storage).
Do NOT run `--download` for the full 60-meeting corpus on a lightweight local laptop.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

# Allow direct invocation without requiring editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from meetingai.config import load_config
from meetingai.dataset import run_prepare_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download AMI Edinburgh Scenario WAVs/annotations (idempotent/resumable) "
            "and build fixed 44/8/8 train/val/test manifests."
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
        default=None,
        help="Directory for the 60 `.Mix-Headset.wav` files.",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=None,
        help="Directory containing extracted `words/`, `segments/`, `corpusResources/`.",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=None,
        help="Output directory for train.json, val.json, test.json, CSVs, and summary.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing AMI WAV files and manual annotations v1.6.2 before parsing.",
    )
    parser.add_argument(
        "--annotations-zip",
        type=Path,
        default=None,
        help="Optional local path to pre-downloaded `ami_public_manual_1.6.2.zip`.",
    )
    parser.add_argument(
        "--pack-same-speaker",
        action="store_true",
        help="Merge consecutive same-speaker non-overlapping train/val clips separated by short pauses.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of concurrent download workers (default from config).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download files even if valid local copies already exist.",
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

    config = load_config(args.config)
    summary = run_prepare_pipeline(
        config=config,
        audio_dir=args.audio_dir,
        annotations_dir=args.annotations_dir,
        manifests_dir=args.manifests_dir,
        download=args.download,
        annotations_zip_path=args.annotations_zip,
        pack_same_speaker=args.pack_same_speaker if args.pack_same_speaker else None,
        max_workers=args.workers,
        force_download=args.force_download,
    )
    print(json.dumps(summary["manifests"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
