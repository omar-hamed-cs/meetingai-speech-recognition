"""Public data schemas and GUI contract for MeetingAI."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

ModelMode = Literal["baseline", "finetuned", "multilingual"]
PipelineStatus = Literal["ok", "no_speech", "error"]
ThresholdMode = Literal["adaptive", "fixed"]
AudioSource = str | Path | tuple[np.ndarray, int]
ProgressCallback = Callable[[str, float], None]


class InvalidAudioError(ValueError):
    """Raised when an input audio file or array cannot be decoded or validated."""


def format_timestamp(seconds: float) -> str:
    """Format a non-negative timestamp in seconds as MM:SS or HH:MM:SS."""
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


@dataclass(frozen=True)
class TimeSegment:
    """A half-open time interval [start, end] in seconds on the meeting timeline."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.start < 0.0:
            raise ValueError(f"Segment start must be >= 0, got {self.start}")
        if self.end < self.start:
            raise ValueError(
                f"Segment end ({self.end}) must be >= start ({self.start})"
            )

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlap_duration(self, other: TimeSegment) -> float:
        """Return positive overlap duration in seconds, or 0.0 if disjoint."""
        return max(0.0, min(self.end, other.end) - max(self.start, other.start))

    def overlaps(self, other: TimeSegment, tolerance: float = 0.0) -> bool:
        """Return True if intervals overlap strictly by more than `tolerance` seconds."""
        return self.overlap_duration(other) > tolerance

    def to_dict(self) -> dict[str, float]:
        return {
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "duration": round(float(self.duration), 4),
        }


@dataclass
class VADConfig:
    """Configuration for short-frame energy-based VAD and <=30s chunking."""

    frame_length_ms: float = 25.0
    hop_length_ms: float = 10.0
    threshold_mode: ThresholdMode = "adaptive"
    energy_threshold: float = 0.015
    adaptive_percentile: float = 15.0
    adaptive_multiplier: float = 2.5
    adaptive_min_floor: float = 0.005
    hangover_sec: float = 0.15
    min_speech_sec: float = 0.25
    merge_gap_sec: float = 0.5
    max_chunk_sec: float = 30.0
    split_search_start_sec: float = 22.0
    forced_split_overlap_sec: float = 0.4

    def __post_init__(self) -> None:
        if self.frame_length_ms <= 0 or self.hop_length_ms <= 0:
            raise ValueError("frame_length_ms and hop_length_ms must be > 0")
        if self.threshold_mode not in ("adaptive", "fixed"):
            raise ValueError(
                f"threshold_mode must be 'adaptive' or 'fixed', got {self.threshold_mode!r}"
            )
        if self.energy_threshold < 0 or self.adaptive_min_floor < 0:
            raise ValueError("Energy thresholds must be >= 0")
        if not (0.0 <= self.adaptive_percentile <= 100.0):
            raise ValueError("adaptive_percentile must be within [0, 100]")
        if self.max_chunk_sec <= 0.0 or self.max_chunk_sec > 30.0:
            raise ValueError(
                f"max_chunk_sec must be in (0, 30], got {self.max_chunk_sec}"
            )
        if not (0.0 <= self.split_search_start_sec < self.max_chunk_sec):
            raise ValueError(
                "split_search_start_sec must satisfy 0 <= split_search_start_sec < max_chunk_sec"
            )
        if self.forced_split_overlap_sec < 0.0:
            raise ValueError("forced_split_overlap_sec must be >= 0")


@dataclass(frozen=True)
class SpeakerTurn:
    """An anonymous speaker activity interval produced by diarization."""

    speaker: str
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.start < 0.0 or self.end < self.start:
            raise ValueError(
                f"Invalid SpeakerTurn bounds: start={self.start}, end={self.end}"
            )

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_segment(self) -> TimeSegment:
        return TimeSegment(start=self.start, end=self.end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "duration": round(float(self.duration), 4),
        }


@dataclass
class TranscriptEntry:
    """A single chronological, speaker-attributed transcript entry."""

    id: int
    start: float
    end: float
    speaker: str
    text: str
    language: str | None = "en"
    language_name: str | None = "English"
    language_confidence: float | None = None
    overlap_ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.start < 0.0 or self.end < self.start:
            raise ValueError(
                f"Invalid TranscriptEntry bounds: start={self.start}, end={self.end}"
            )

    @property
    def duration(self) -> float:
        return self.end - self.start

    def format_timerange(self) -> str:
        return f"{format_timestamp(self.start)} - {format_timestamp(self.end)}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "speaker": self.speaker,
            "text": self.text,
            "language": self.language,
            "language_name": self.language_name,
            "language_confidence": (
                round(float(self.language_confidence), 4)
                if self.language_confidence is not None
                else None
            ),
            "overlap_ratio": round(float(self.overlap_ratio), 4),
        }


@dataclass
class AudioFeatures:
    """Framework-agnostic NumPy acoustic features for GUI visualization."""

    sample_rate: int
    duration_sec: float
    waveform_preview: np.ndarray
    waveform_times: np.ndarray
    spectrogram_db: np.ndarray
    spectrogram_freqs: np.ndarray
    spectrogram_times: np.ndarray
    mfcc: np.ndarray
    mfcc_times: np.ndarray
    frame_energies: np.ndarray
    frame_times: np.ndarray
    vad_threshold_used: float

    def summary_dict(self) -> dict[str, Any]:
        """Return lightweight shape metadata (never raw feature arrays)."""
        return {
            "sample_rate": int(self.sample_rate),
            "duration_sec": round(float(self.duration_sec), 4),
            "waveform_preview_shape": list(self.waveform_preview.shape),
            "spectrogram_db_shape": list(self.spectrogram_db.shape),
            "mfcc_shape": list(self.mfcc.shape),
            "vad_threshold_used": round(float(self.vad_threshold_used), 6),
        }


@dataclass
class PipelineRequest:
    """Typed request contract accepted by MeetingAIPipeline."""

    audio_source: AudioSource
    num_speakers: int = 2
    model_mode: ModelMode = "finetuned"
    finetuned_checkpoint: str | Path | None = None
    vad_config: VADConfig | None = None
    extract_features: bool = True
    progress_callback: ProgressCallback | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.num_speakers, int) or not (2 <= self.num_speakers <= 4):
            raise ValueError(
                f"num_speakers must be an integer between 2 and 4, got {self.num_speakers!r}"
            )
        if self.model_mode not in ("baseline", "finetuned", "multilingual"):
            raise ValueError(
                "model_mode must be one of 'baseline', 'finetuned', 'multilingual', "
                f"got {self.model_mode!r}"
            )


@dataclass
class PipelineResult:
    """Structured output returned to any GUI or CLI caller."""

    status: PipelineStatus
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    features: AudioFeatures | None = None
    vad_segments: list[TimeSegment] = field(default_factory=list)
    speaker_turns: list[SpeakerTurn] = field(default_factory=list)
    transcript: list[TranscriptEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def search(
        self,
        query: str = "",
        speaker: str | None = None,
        language: str | None = None,
        case_sensitive: bool = False,
    ) -> list[TranscriptEntry]:
        """Filter transcript entries by substring query, speaker label, and/or language."""
        needle = query if case_sensitive else query.lower()
        target_speaker = speaker.strip().lower() if speaker else None
        target_lang = language.strip().lower() if language else None

        matches: list[TranscriptEntry] = []
        for entry in self.transcript:
            if target_speaker and entry.speaker.strip().lower() != target_speaker:
                continue
            if target_lang:
                entry_lang = (entry.language or "").strip().lower()
                entry_lang_name = (entry.language_name or "").strip().lower()
                if target_lang not in (entry_lang, entry_lang_name):
                    continue
            if needle:
                haystack = entry.text if case_sensitive else entry.text.lower()
                if needle not in haystack:
                    continue
            matches.append(entry)
        return matches

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to a JSON-safe dictionary (omits raw NumPy arrays)."""
        return {
            "status": self.status,
            "error_message": self.error_message,
            "metadata": dict(self.metadata),
            "features_summary": (
                self.features.summary_dict() if self.features is not None else None
            ),
            "vad_segments": [seg.to_dict() for seg in self.vad_segments],
            "speaker_turns": [turn.to_dict() for turn in self.speaker_turns],
            "transcript": [entry.to_dict() for entry in self.transcript],
            "warnings": list(self.warnings),
        }

    def export_txt(
        self,
        path: str | Path | None = None,
        include_language: bool | None = None,
    ) -> str:
        """Render a human-readable transcript and optionally write it to `path`."""
        if include_language is None:
            languages = {e.language for e in self.transcript if e.language}
            include_language = (
                self.metadata.get("model_mode") == "multilingual"
                or len(languages) > 1
                or any(lang != "en" for lang in languages)
            )

        lines: list[str] = []
        for entry in self.transcript:
            lang_part = ""
            if include_language and entry.language:
                lang_part = f" [{entry.language}]"
            lines.append(
                f"[{entry.format_timerange()}] {entry.speaker}{lang_part}: {entry.text}"
            )
        rendered = "\n".join(lines)

        if path is not None:
            dest = Path(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(rendered + ("\n" if rendered else ""), encoding="utf-8")

        return rendered

    def export_json(
        self,
        path: str | Path | None = None,
        indent: int = 2,
    ) -> str:
        """Serialize `to_dict()` to UTF-8 JSON and optionally write it to `path`."""
        rendered = json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

        if path is not None:
            dest = Path(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(rendered + "\n", encoding="utf-8")

        return rendered
