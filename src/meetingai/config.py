"""Configuration dataclasses, YAML loader, and AMI 44/8/8 split enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from meetingai.schemas import VADConfig

# Official Edinburgh scenario-only split from the project specification:
# 15 sessions (ES2002-ES2016) x 4 parts (a-d) = 60 meetings (44 train / 8 val / 8 test)
DEFAULT_TRAIN_SESSIONS: tuple[str, ...] = (
    "ES2002",
    "ES2005",
    "ES2006",
    "ES2007",
    "ES2008",
    "ES2009",
    "ES2010",
    "ES2012",
    "ES2013",
    "ES2015",
    "ES2016",
)
DEFAULT_VAL_SESSIONS: tuple[str, ...] = ("ES2003", "ES2011")
DEFAULT_TEST_SESSIONS: tuple[str, ...] = ("ES2004", "ES2014")
DEFAULT_PARTS: tuple[str, ...] = ("a", "b", "c", "d")
DEFAULT_SPEAKERS: tuple[str, ...] = ("A", "B", "C", "D")


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


@dataclass
class PathsConfig:
    audio_dir: str = "data/audio"
    annotations_dir: str = "data/annotations"
    manifests_dir: str = "data/manifests"
    checkpoints_dir: str = "checkpoints"
    results_dir: str = "results"


@dataclass
class AMISplitConfig:
    """Fixed Edinburgh scenario-only AMI split with zero-leakage validation."""

    train_sessions: tuple[str, ...] = DEFAULT_TRAIN_SESSIONS
    val_sessions: tuple[str, ...] = DEFAULT_VAL_SESSIONS
    test_sessions: tuple[str, ...] = DEFAULT_TEST_SESSIONS
    parts: tuple[str, ...] = DEFAULT_PARTS
    enforce_official_counts: bool = True

    def __post_init__(self) -> None:
        self.train_sessions = tuple(self.train_sessions)
        self.val_sessions = tuple(self.val_sessions)
        self.test_sessions = tuple(self.test_sessions)
        self.parts = tuple(self.parts)

        self._validate_unique("train_sessions", self.train_sessions)
        self._validate_unique("val_sessions", self.val_sessions)
        self._validate_unique("test_sessions", self.test_sessions)

        train_set = set(self.train_sessions)
        val_set = set(self.val_sessions)
        test_set = set(self.test_sessions)

        if train_set & val_set:
            raise ValueError(f"Leakage between train and val: {sorted(train_set & val_set)}")
        if train_set & test_set:
            raise ValueError(f"Leakage between train and test: {sorted(train_set & test_set)}")
        if val_set & test_set:
            raise ValueError(f"Leakage between val and test: {sorted(val_set & test_set)}")

        if self.enforce_official_counts:
            if len(self.train_meetings) != 44:
                raise ValueError(
                    f"Expected 44 training meetings, got {len(self.train_meetings)}"
                )
            if len(self.val_meetings) != 8:
                raise ValueError(
                    f"Expected 8 validation meetings, got {len(self.val_meetings)}"
                )
            if len(self.test_meetings) != 8:
                raise ValueError(
                    f"Expected 8 test meetings, got {len(self.test_meetings)}"
                )

    @staticmethod
    def _validate_unique(name: str, items: tuple[str, ...]) -> None:
        if len(set(items)) != len(items):
            raise ValueError(f"Duplicate entries found in {name}: {items}")

    def _expand(self, sessions: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(f"{session}{part}" for session in sessions for part in self.parts)

    @property
    def train_meetings(self) -> tuple[str, ...]:
        return self._expand(self.train_sessions)

    @property
    def val_meetings(self) -> tuple[str, ...]:
        return self._expand(self.val_sessions)

    @property
    def test_meetings(self) -> tuple[str, ...]:
        return self._expand(self.test_sessions)

    @property
    def all_meetings(self) -> tuple[str, ...]:
        return self.train_meetings + self.val_meetings + self.test_meetings

    def split_for_meeting(self, meeting_id: str) -> str:
        if meeting_id in self.train_meetings:
            return "train"
        if meeting_id in self.val_meetings:
            return "val"
        if meeting_id in self.test_meetings:
            return "test"
        raise KeyError(f"Meeting ID {meeting_id!r} is not part of the fixed AMI split")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_sessions": list(self.train_sessions),
            "val_sessions": list(self.val_sessions),
            "test_sessions": list(self.test_sessions),
            "train_meetings": list(self.train_meetings),
            "val_meetings": list(self.val_meetings),
            "test_meetings": list(self.test_meetings),
            "counts": {
                "train": len(self.train_meetings),
                "val": len(self.val_meetings),
                "test": len(self.test_meetings),
                "total": len(self.all_meetings),
            },
        }


@dataclass
class AMIConfig:
    audio_base_url: str = (
        "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/"
    )
    annotations_url: str = (
        "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
    )
    annotations_download_page: str = "https://groups.inf.ed.ac.uk/ami/download/"
    parts: tuple[str, ...] = DEFAULT_PARTS
    speakers: tuple[str, ...] = DEFAULT_SPEAKERS
    splits: AMISplitConfig = field(default_factory=AMISplitConfig)

    def __post_init__(self) -> None:
        self.parts = tuple(self.parts)
        self.speakers = tuple(self.speakers)


@dataclass
class DatasetPrepConfig:
    min_duration_sec: float = 0.3
    max_duration_sec: float = 30.0
    overlap_tolerance_sec: float = 0.0
    pack_same_speaker: bool = False
    pack_max_gap_sec: float = 0.5
    pack_max_duration_sec: float = 20.0
    download_workers: int = 2

    def __post_init__(self) -> None:
        if self.min_duration_sec < 0.0 or self.max_duration_sec <= self.min_duration_sec:
            raise ValueError("Invalid min_duration_sec / max_duration_sec bounds")
        if self.max_duration_sec > 30.0:
            raise ValueError("max_duration_sec must not exceed 30.0 seconds for Whisper")
        if self.pack_max_duration_sec > self.max_duration_sec:
            raise ValueError("pack_max_duration_sec cannot exceed max_duration_sec")


@dataclass
class AudioConfig:
    target_sr: int = 16000
    mono: bool = True
    normalize: bool = True
    n_fft: int = 512
    hop_length: int = 160
    n_mels: int = 80
    n_mfcc: int = 13
    waveform_preview_points: int = 4000


@dataclass
class ASRConfig:
    baseline_model_id: str = "openai/whisper-small.en"
    multilingual_model_id: str = "openai/whisper-small"
    finetuned_checkpoint: str | None = None
    beam_size: int = 1
    max_new_tokens: int = 224
    dedup_max_ngram: int = 8
    multilingual_min_confidence: float = 0.5
    multilingual_short_chunk_sec: float = 1.0


@dataclass
class FineTuneConfig:
    bf16: bool = True
    save_dtype: str = "bf16"
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 1.0e-5
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2
    apply_spec_augment: bool = True
    seed: int = 42


@dataclass
class DiarizationConfig:
    model_id: str = "speechbrain/spkrec-ecapa-voxceleb"
    window_sec: float = 1.5
    hop_sec: float = 0.5
    min_window_sec: float = 0.4
    mean_center: bool = True
    l2_normalize: bool = True
    kmeans_n_init: int = 20
    kmeans_random_state: int = 42
    smooth_window_frames: int = 3
    min_turn_sec: float = 0.5
    merge_gap_sec: float = 0.3


@dataclass
class EvaluationConfig:
    test_num_speakers: int = 4
    diarization_frame_step_sec: float = 0.1


@dataclass
class MeetingAIConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    ami: AMIConfig = field(default_factory=AMIConfig)
    dataset_prep: DatasetPrepConfig = field(default_factory=DatasetPrepConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    finetune: FineTuneConfig = field(default_factory=FineTuneConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def _filter_kwargs(cls: type[Any], data: dict[str, Any] | None) -> dict[str, Any]:
    if not data:
        return {}
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return dict(data)


def load_config(config_path: str | Path | None = None) -> MeetingAIConfig:
    """Load MeetingAIConfig from YAML, defaulting to `configs/default.yaml`."""
    path = Path(config_path) if config_path is not None else _default_config_path()
    if not path.exists():
        if config_path is not None:
            raise FileNotFoundError(f"Config file not found: {path}")
        return MeetingAIConfig()

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Top-level YAML config must be a mapping: {path}")

    ami_raw = dict(raw.get("ami") or {})
    splits_raw = ami_raw.pop("splits", None) or {}
    parts = tuple(ami_raw.get("parts", DEFAULT_PARTS))
    splits = AMISplitConfig(
        **_filter_kwargs(AMISplitConfig, {**splits_raw, "parts": parts})
    )
    ami_cfg = AMIConfig(**_filter_kwargs(AMIConfig, ami_raw), splits=splits)

    return MeetingAIConfig(
        paths=PathsConfig(**_filter_kwargs(PathsConfig, raw.get("paths"))),
        ami=ami_cfg,
        dataset_prep=DatasetPrepConfig(
            **_filter_kwargs(DatasetPrepConfig, raw.get("dataset_prep"))
        ),
        audio=AudioConfig(**_filter_kwargs(AudioConfig, raw.get("audio"))),
        vad=VADConfig(**_filter_kwargs(VADConfig, raw.get("vad"))),
        asr=ASRConfig(**_filter_kwargs(ASRConfig, raw.get("asr"))),
        finetune=FineTuneConfig(**_filter_kwargs(FineTuneConfig, raw.get("finetune"))),
        diarization=DiarizationConfig(
            **_filter_kwargs(DiarizationConfig, raw.get("diarization"))
        ),
        evaluation=EvaluationConfig(
            **_filter_kwargs(EvaluationConfig, raw.get("evaluation"))
        ),
    )
