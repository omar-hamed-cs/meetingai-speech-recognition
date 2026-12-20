"""MeetingAI: Intelligent Meeting Assistant — Streamlit Interactive GUI."""

from __future__ import annotations

import hashlib
import html
import inspect
import mimetypes
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Sequence

# Allow running directly with `streamlit run app.py` without requiring editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import matplotlib.pyplot as plt
import streamlit as st

from meetingai.alignment import SIMULTANEOUS_SPEECH_WARNING
from meetingai.asr import language_name_from_code
from meetingai.config import MeetingAIConfig, load_config
from meetingai.pipeline import MeetingAIPipeline
from meetingai.schemas import (
    ModelMode,
    PipelineRequest,
    PipelineResult,
    ProgressCallback,
    TranscriptEntry,
    VADConfig,
    format_timestamp,
)
from meetingai.viz import plot_mfcc, plot_spectrogram, plot_waveform

# ---------------------------------------------------------------------------
# UI Constants & Model Mode Mapping
# ---------------------------------------------------------------------------

MODEL_MODE_LABELS: dict[str, ModelMode] = {
    "Baseline (whisper-small.en)": "baseline",
    "Fine-Tuned (AMI whisper-small.en)": "finetuned",
    "Multilingual (Auto Language Detection)": "multilingual",
}

STAGE_PROGRESS_LABELS: dict[str, str] = {
    "loading_audio": "Loading and normalizing audio (mono 16 kHz)...",
    "vad": "Detecting speech segments (energy-based VAD)...",
    "features": "Extracting waveform, log-power spectrogram, and MFCCs...",
    "asr": "Transcribing speech chunks with Whisper...",
    "diarization": "Extracting ECAPA-TDNN embeddings and clustering speakers...",
    "alignment": "Aligning transcript segments to speaker turns...",
    "done": "Analysis complete.",
}

SIMULTANEOUS_SPEECH_NOTE = (
    "Simultaneous Speech Limitation: MeetingAI processes recordings as a single mono "
    "mixture and assigns one hard speaker label per speech window via K-Means without "
    "source separation. When multiple speakers talk simultaneously, overlapping speech "
    "is attributed to the dominant active speaker."
)

# Matches `src/meetingai/viz.py` `_SPEAKER_PALETTE` for visual consistency
SPEAKER_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#16a34a",
    "#ea580c",
    "#9333ea",
    "#0891b2",
    "#dc2626",
)

_HF_REPO_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_LOCAL_DIR_PREFIXES = (
    "checkpoints/",
    "checkpoint/",
    "models/",
    "model/",
    "data/",
    "results/",
    "content/",
    "drive/",
    "tmp/",
    "home/",
    "users/",
)
_CHECKPOINT_MARKER_FILES = (
    "config.json",
    "adapter_config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
)
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Pure, Offline-Testable Helper Functions
# ---------------------------------------------------------------------------


def supports_audio_input() -> bool:
    """Return True when the installed Streamlit version exposes `st.audio_input`."""
    return callable(getattr(st, "audio_input", None))


def _stretch_kwargs(widget_fn: Any) -> dict[str, Any]:
    """Return version-appropriate full-width layout kwargs without deprecation warnings."""
    try:
        params = inspect.signature(widget_fn).parameters
        if "width" in params:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


def format_duration_label(seconds: float | None) -> str:
    """Format a recording duration in seconds as `MM:SS` (or `HH:MM:SS`)."""
    if seconds is None:
        return "00:00"
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return "00:00"
    if val < 0.0:
        val = 0.0
    return format_timestamp(val)


def format_runtime_label(seconds: float | None) -> str:
    """Format pipeline processing runtime cleanly for KPI cards."""
    if seconds is None:
        return "—"
    try:
        val = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "—"
    if val >= 60.0:
        return f"{format_timestamp(val)} ({val:.1f}s)"
    return f"{val:.2f} s"


def format_stage_label(stage: str) -> str:
    """Resolve an internal pipeline stage identifier to a friendly UI status label."""
    return STAGE_PROGRESS_LABELS.get(stage, f"Running {stage.replace('_', ' ')}...")


def format_language_badge(entry: TranscriptEntry) -> str:
    """Format a compact language badge string (name, ISO code, and optional confidence)."""
    code = (entry.language or "").strip().lower()
    name = (entry.language_name or "").strip()
    if not name and code:
        name = language_name_from_code(code)
    if not name and not code:
        label = "Unknown"
    elif name and code:
        label = f"{name} ({code})"
    else:
        label = name or code.upper()

    if entry.language_confidence is not None:
        conf_pct = max(0.0, min(100.0, float(entry.language_confidence) * 100.0))
        return f"{label} · {conf_pct:.0f}%"
    return label


def speaker_color_for(
    speaker: str,
    ordered_speakers: Sequence[str] | None = None,
) -> str:
    """Return a deterministic hex color matching `viz.plot_waveform`."""
    if ordered_speakers:
        try:
            idx = list(ordered_speakers).index(speaker)
            return SPEAKER_PALETTE[idx % len(SPEAKER_PALETTE)]
        except ValueError:
            pass
    match = re.search(r"(\d+)$", speaker.strip())
    if match:
        idx = max(0, int(match.group(1)) - 1)
        return SPEAKER_PALETTE[idx % len(SPEAKER_PALETTE)]
    return SPEAKER_PALETTE[abs(hash(speaker)) % len(SPEAKER_PALETTE)]


def validate_finetuned_checkpoint(
    checkpoint_value: str | None,
) -> tuple[bool, str, str]:
    """Validate a local Whisper checkpoint directory path or Hugging Face Hub repo ID.

    Returns:
        `(is_valid, kind, message)` where `kind` is `"local"`, `"hub"`, or `"invalid"`.
    """
    raw = (checkpoint_value or "").strip()
    if not raw:
        return (
            False,
            "invalid",
            "Enter a local checkpoint directory (e.g. `checkpoints/whisper_small_en_ami/best_model`) "
            "or a Hugging Face Hub repo ID (e.g. `username/whisper-small-en-ami`).",
        )

    expanded = Path(raw).expanduser()
    if expanded.exists():
        if not expanded.is_dir():
            return (
                False,
                "invalid",
                f"Expected a checkpoint directory (containing `config.json` and weights), "
                f"not a file: `{raw}`.",
            )
        has_marker = any((expanded / fname).is_file() for fname in _CHECKPOINT_MARKER_FILES)
        if not has_marker:
            return (
                False,
                "invalid",
                f"Directory exists but does not contain Whisper checkpoint files "
                f"(`config.json`, `adapter_config.json`, or model weights): `{raw}`.",
            )
        return True, "local", f"Verified local checkpoint directory: `{expanded}`"

    looks_local = (
        raw.startswith(("/", "./", "../", "~"))
        or "\\" in raw
        or bool(_WINDOWS_DRIVE_RE.match(raw))
        or raw.count("/") != 1
        or raw.lower().startswith(_LOCAL_DIR_PREFIXES)
    )
    if looks_local:
        return (
            False,
            "invalid",
            f"Local checkpoint path does not exist: `{raw}`.",
        )

    if _HF_REPO_ID_RE.match(raw):
        return (
            True,
            "hub",
            f"Will load fine-tuned model from Hugging Face Hub repo `{raw}`.",
        )

    return (
        False,
        "invalid",
        f"Invalid checkpoint path or Hugging Face Hub repo ID: `{raw}`.",
    )


def build_transcript_rows(
    entries: Sequence[TranscriptEntry],
) -> list[dict[str, Any]]:
    """Build chronological display dictionaries for transcript entries."""
    ordered = sorted(entries, key=lambda e: (e.start, e.end, e.id))
    rows: list[dict[str, Any]] = []
    for entry in ordered:
        rows.append(
            {
                "id": int(entry.id),
                "start": float(entry.start),
                "end": float(entry.end),
                "start_label": format_timestamp(entry.start),
                "end_label": format_timestamp(entry.end),
                "timerange": entry.format_timerange(),
                "speaker": entry.speaker,
                "language": entry.language or "",
                "language_name": entry.language_name or "",
                "language_badge": format_language_badge(entry),
                "language_confidence": entry.language_confidence,
                "text": entry.text,
            }
        )
    return rows


def highlight_search_html(
    text: str,
    query: str = "",
    case_sensitive: bool = False,
) -> str:
    """Safely escape text for HTML and highlight substring matches of `query`."""
    needle = query.strip()
    if not needle:
        return html.escape(text)

    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(re.escape(needle), flags=flags)

    parts: list[str] = []
    cursor = 0
    for match in pattern.finditer(text):
        parts.append(html.escape(text[cursor : match.start()]))
        parts.append(
            "<mark class='meetingai-hl'>"
            f"{html.escape(text[match.start() : match.end()])}"
            "</mark>"
        )
        cursor = match.end()
    parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def collect_filter_options(
    result: PipelineResult,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Collect unique ordered speaker labels and `(iso_code, display_name)` language options."""
    speakers: list[str] = []
    seen_speakers: set[str] = set()
    for turn in result.speaker_turns:
        if turn.speaker not in seen_speakers:
            seen_speakers.add(turn.speaker)
            speakers.append(turn.speaker)
    for entry in result.transcript:
        if entry.speaker not in seen_speakers:
            seen_speakers.add(entry.speaker)
            speakers.append(entry.speaker)

    languages: list[tuple[str, str]] = []
    seen_langs: set[str] = set()
    for entry in result.transcript:
        code = (entry.language or "").strip().lower()
        name = (entry.language_name or "").strip() or (
            language_name_from_code(code) if code else ""
        )
        key = code or name.lower()
        if key and key not in seen_langs:
            seen_langs.add(key)
            display = f"{name} ({code})" if name and code else (name or code.upper())
            languages.append((code or name, display))

    return speakers, languages


def build_summary_metrics(result: PipelineResult) -> dict[str, Any]:
    """Compute display-ready summary KPI values from a `PipelineResult`."""
    meta = result.metadata or {}
    duration_sec = meta.get("duration_sec")
    if duration_sec is None and result.features is not None:
        duration_sec = result.features.duration_sec

    runtime_sec = meta.get("processing_time_sec")
    speakers_requested = int(meta.get("num_speakers_requested", 0) or 0)
    speakers_found = int(meta.get("num_speakers_found", 0) or 0)
    if speakers_found == 0 and result.transcript:
        speakers_found = len({e.speaker for e in result.transcript})

    _, languages = collect_filter_options(result)
    vad_threshold = (
        result.features.vad_threshold_used if result.features is not None else None
    )

    speakers_label = (
        f"{speakers_found} / {speakers_requested}"
        if speakers_requested > 0
        else str(speakers_found)
    )
    return {
        "duration_label": format_duration_label(duration_sec),
        "runtime_label": format_runtime_label(runtime_sec),
        "speakers_found": speakers_found,
        "speakers_requested": speakers_requested,
        "speakers_label": speakers_label,
        "segments_count": len(result.transcript),
        "vad_chunks_count": len(result.vad_segments),
        "languages": [display for _, display in languages],
        "vad_threshold_used": vad_threshold,
    }


def _safe_export_stem(source_name: str) -> str:
    stem = Path(source_name or "meeting").stem
    cleaned = _SAFE_STEM_RE.sub("_", stem).strip("._-")
    return cleaned or "meeting"


def build_export_payloads(
    result: PipelineResult,
    source_name: str = "meeting",
) -> dict[str, tuple[str, str, str]]:
    """Build `(filename, text_payload, mime_type)` pairs for TXT and JSON export buttons."""
    stem = _safe_export_stem(source_name)
    return {
        "txt": (
            f"{stem}_transcript.txt",
            result.export_txt(),
            "text/plain; charset=utf-8",
        ),
        "json": (
            f"{stem}_transcript.json",
            result.export_json(),
            "application/json; charset=utf-8",
        ),
    }


def guess_audio_mime(filename: str) -> str:
    """Return a clean browser playback MIME type for WAV/MP3 recordings."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".mp3":
        return "audio/mpeg"
    if ext == ".wav":
        return "audio/wav"
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "audio/wav"


def execute_pipeline_on_bytes(
    pipeline: MeetingAIPipeline,
    audio_bytes: bytes,
    filename: str,
    num_speakers: int,
    model_mode: ModelMode,
    finetuned_checkpoint: str | None = None,
    vad_config: VADConfig | None = None,
    extract_features: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Run `MeetingAIPipeline` on uploaded/recorded bytes via a cleaned-up temp file."""
    suffix = Path(filename or "recording.wav").suffix.lower() or ".wav"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="meetingai_",
            suffix=suffix,
            delete=False,
        ) as handle:
            handle.write(audio_bytes)
            tmp_path = Path(handle.name)

        request = PipelineRequest(
            audio_source=tmp_path,
            num_speakers=int(num_speakers),
            model_mode=model_mode,
            finetuned_checkpoint=(
                finetuned_checkpoint.strip()
                if isinstance(finetuned_checkpoint, str) and finetuned_checkpoint.strip()
                else None
            ),
            vad_config=vad_config,
            extract_features=extract_features,
            progress_callback=progress_callback,
        )
        result = pipeline.run(request)
        result.metadata = dict(result.metadata)
        result.metadata["source"] = filename or "recording.wav"
        return result
    except Exception as exc:  # noqa: BLE001
        return PipelineResult(
            status="error",
            error_message=str(exc),
            metadata={
                "source": filename or "recording.wav",
                "model_mode": model_mode,
                "num_speakers_requested": int(num_speakers),
            },
        )
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Cached Backend Resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Initializing MeetingAI pipeline...")
def get_pipeline() -> MeetingAIPipeline:
    """Load and cache a single `MeetingAIPipeline` across Streamlit reruns.

    Switching audio files, changing speaker counts (k = 2..4), or adjusting VAD
    parameters reuses already-loaded Whisper and ECAPA-TDNN weights in memory.
    """
    return MeetingAIPipeline(config=load_config())


# ---------------------------------------------------------------------------
# Streamlit UI Rendering Components
# ---------------------------------------------------------------------------

_CUSTOM_CSS = """
<style>
.meetingai-hero {
    padding: 1.05rem 1.35rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.09), rgba(16, 185, 129, 0.06));
    margin-bottom: 1rem;
}
.meetingai-hero h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.85rem;
    line-height: 1.2;
}
.meetingai-hero p {
    margin: 0;
    opacity: 0.85;
    font-size: 0.96rem;
}
.meetingai-entry {
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-left-width: 4px;
    border-radius: 10px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.6rem;
    background: rgba(128, 128, 128, 0.04);
}
.meetingai-entry-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.35rem;
    font-size: 0.84rem;
}
.meetingai-speaker-pill {
    display: inline-block;
    padding: 0.12rem 0.55rem;
    border-radius: 999px;
    color: #ffffff;
    font-weight: 600;
    font-size: 0.78rem;
}
.meetingai-time-badge {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    padding: 0.1rem 0.45rem;
    border-radius: 6px;
    background: rgba(128, 128, 128, 0.14);
    font-size: 0.78rem;
}
.meetingai-lang-badge {
    padding: 0.1rem 0.48rem;
    border-radius: 999px;
    border: 1px solid rgba(128, 128, 128, 0.30);
    font-size: 0.76rem;
    opacity: 0.9;
}
.meetingai-entry-text {
    font-size: 0.97rem;
    line-height: 1.5;
    margin: 0;
}
.meetingai-hl {
    background-color: rgba(250, 204, 21, 0.45);
    color: inherit;
    padding: 0.02rem 0.18rem;
    border-radius: 3px;
}
</style>
"""


def _init_vad_session_defaults(default_vad: VADConfig) -> None:
    defaults: dict[str, Any] = {
        "vad_threshold_mode": default_vad.threshold_mode,
        "vad_energy_threshold": float(default_vad.energy_threshold),
        "vad_adaptive_percentile": float(default_vad.adaptive_percentile),
        "vad_adaptive_multiplier": float(default_vad.adaptive_multiplier),
        "vad_adaptive_min_floor": float(default_vad.adaptive_min_floor),
        "vad_hangover_sec": float(default_vad.hangover_sec),
        "vad_min_speech_sec": float(default_vad.min_speech_sec),
        "vad_merge_gap_sec": float(default_vad.merge_gap_sec),
        "vad_max_chunk_sec": float(default_vad.max_chunk_sec),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_vad_session_defaults(default_vad: VADConfig) -> None:
    st.session_state["vad_threshold_mode"] = default_vad.threshold_mode
    st.session_state["vad_energy_threshold"] = float(default_vad.energy_threshold)
    st.session_state["vad_adaptive_percentile"] = float(default_vad.adaptive_percentile)
    st.session_state["vad_adaptive_multiplier"] = float(default_vad.adaptive_multiplier)
    st.session_state["vad_adaptive_min_floor"] = float(default_vad.adaptive_min_floor)
    st.session_state["vad_hangover_sec"] = float(default_vad.hangover_sec)
    st.session_state["vad_min_speech_sec"] = float(default_vad.min_speech_sec)
    st.session_state["vad_merge_gap_sec"] = float(default_vad.merge_gap_sec)
    st.session_state["vad_max_chunk_sec"] = float(default_vad.max_chunk_sec)


def render_sidebar(
    config: MeetingAIConfig,
) -> tuple[int, ModelMode, str | None, bool, str, VADConfig]:
    """Render sidebar controls and return `(num_speakers, model_mode, ckpt, ckpt_ok, ckpt_msg, vad_cfg)`."""
    default_vad = config.vad
    _init_vad_session_defaults(default_vad)

    with st.sidebar:
        st.header("MeetingAI Controls")

        num_speakers = st.select_slider(
            "Number of Speakers (k)",
            options=[2, 3, 4],
            value=2,
            help="Expected number of meeting speakers for ECAPA-TDNN + K-Means diarization.",
        )

        mode_label = st.radio(
            "ASR Model Mode",
            options=list(MODEL_MODE_LABELS.keys()),
            index=0,
            help=(
                "Choose pretrained English Whisper, your AMI fine-tuned checkpoint, "
                "or Multilingual mode with automatic per-chunk language detection."
            ),
        )
        model_mode: ModelMode = MODEL_MODE_LABELS[mode_label]

        checkpoint_input: str | None = None
        checkpoint_valid = True
        checkpoint_msg = ""

        if model_mode == "finetuned":
            default_ckpt = config.asr.finetuned_checkpoint or ""
            checkpoint_input = st.text_input(
                "Fine-Tuned Checkpoint Path or HF Hub Repo ID",
                value=default_ckpt,
                placeholder="checkpoints/whisper_small_en_ami/best_model",
                help=(
                    "Provide either a local directory containing `best_model/` files "
                    "(e.g. `config.json`, `model.safetensors`) or a Hugging Face Hub repo ID."
                ),
            )
            checkpoint_valid, ckpt_kind, checkpoint_msg = validate_finetuned_checkpoint(
                checkpoint_input
            )
            if not checkpoint_valid:
                st.error(checkpoint_msg)
            elif ckpt_kind == "local":
                st.success(checkpoint_msg)
            else:
                st.info(checkpoint_msg)
        elif model_mode == "multilingual":
            st.caption(
                "Uses `openai/whisper-small` to automatically detect the spoken "
                "language per speech chunk and transcribe in that detected language "
                "(no manual language selector)."
            )
        else:
            st.caption(
                f"Uses pretrained `{config.asr.baseline_model_id}` for English ASR."
            )

        st.divider()

        with st.expander("Advanced VAD Settings", expanded=False):
            st.caption(
                "Pre-filled from `configs/default.yaml` (Validation-tuned on AMI "
                "`ES2003` & `ES2011`)."
            )
            threshold_mode = st.selectbox(
                "Threshold Mode",
                options=["adaptive", "fixed"],
                key="vad_threshold_mode",
            )
            if threshold_mode == "adaptive":
                adaptive_percentile = st.slider(
                    "Noise-Floor Percentile",
                    min_value=1.0,
                    max_value=50.0,
                    step=1.0,
                    key="vad_adaptive_percentile",
                )
                adaptive_multiplier = st.slider(
                    "Noise-Floor Multiplier",
                    min_value=1.0,
                    max_value=5.0,
                    step=0.1,
                    key="vad_adaptive_multiplier",
                )
                adaptive_min_floor = st.number_input(
                    "Minimum Energy Floor",
                    min_value=0.0005,
                    max_value=0.1,
                    step=0.0005,
                    format="%.4f",
                    key="vad_adaptive_min_floor",
                )
                energy_threshold = float(st.session_state["vad_energy_threshold"])
            else:
                energy_threshold = st.number_input(
                    "Fixed RMS Energy Threshold",
                    min_value=0.0005,
                    max_value=0.25,
                    step=0.001,
                    format="%.4f",
                    key="vad_energy_threshold",
                )
                adaptive_percentile = float(st.session_state["vad_adaptive_percentile"])
                adaptive_multiplier = float(st.session_state["vad_adaptive_multiplier"])
                adaptive_min_floor = float(st.session_state["vad_adaptive_min_floor"])

            hangover_sec = st.slider(
                "Hangover Padding (s)",
                min_value=0.0,
                max_value=0.5,
                step=0.05,
                key="vad_hangover_sec",
            )
            min_speech_sec = st.slider(
                "Minimum Speech Duration (s)",
                min_value=0.05,
                max_value=1.0,
                step=0.05,
                key="vad_min_speech_sec",
            )
            merge_gap_sec = st.slider(
                "Merge Gap (s)",
                min_value=0.0,
                max_value=2.0,
                step=0.1,
                key="vad_merge_gap_sec",
            )
            max_chunk_sec = st.slider(
                "Max Whisper Chunk (s)",
                min_value=10.0,
                max_value=30.0,
                step=1.0,
                key="vad_max_chunk_sec",
            )
            st.button(
                "Reset to Tuned Defaults",
                on_click=_reset_vad_session_defaults,
                args=(default_vad,),
                **_stretch_kwargs(st.button),
            )

        split_start = min(
            float(default_vad.split_search_start_sec),
            max(1.0, float(max_chunk_sec) - 2.0),
        )
        vad_config = VADConfig(
            frame_length_ms=default_vad.frame_length_ms,
            hop_length_ms=default_vad.hop_length_ms,
            threshold_mode=threshold_mode,
            energy_threshold=float(energy_threshold),
            adaptive_percentile=float(adaptive_percentile),
            adaptive_multiplier=float(adaptive_multiplier),
            adaptive_min_floor=float(adaptive_min_floor),
            hangover_sec=float(hangover_sec),
            min_speech_sec=float(min_speech_sec),
            merge_gap_sec=float(merge_gap_sec),
            max_chunk_sec=float(max_chunk_sec),
            split_search_start_sec=split_start,
            forced_split_overlap_sec=default_vad.forced_split_overlap_sec,
        )

        st.divider()
        st.caption(
            "Pipeline models are cached in memory via `@st.cache_resource` so changing "
            "files, speaker counts, or VAD settings does not reload model weights."
        )

    return (
        int(num_speakers),
        model_mode,
        checkpoint_input,
        checkpoint_valid,
        checkpoint_msg,
        vad_config,
    )


def render_audio_input() -> tuple[bytes | None, str | None]:
    """Render WAV/MP3 uploader (plus optional live microphone recording) and playback."""
    audio_bytes: bytes | None = None
    filename: str | None = None

    if supports_audio_input():
        tab_upload, tab_mic = st.tabs(["Upload Audio (WAV / MP3)", "Live Microphone"])
        with tab_upload:
            uploaded = st.file_uploader(
                "Upload a meeting recording",
                type=["wav", "mp3"],
                help="Supports mono or stereo WAV and MP3 files (auto-resampled to mono 16 kHz).",
                key="meetingai_file_uploader",
            )
        with tab_mic:
            recorded = st.audio_input(
                "Record live meeting audio",
                help="Record directly from your microphone (browser permission required).",
                key="meetingai_audio_input",
            )

        if uploaded is not None and recorded is not None:
            active_src = st.radio(
                "Active audio source",
                options=["Uploaded file", "Microphone recording"],
                horizontal=True,
                key="meetingai_active_source",
            )
            chosen = uploaded if active_src == "Uploaded file" else recorded
            audio_bytes = chosen.getvalue()
            filename = getattr(chosen, "name", None) or (
                "microphone_recording.wav"
                if active_src == "Microphone recording"
                else "uploaded_audio.wav"
            )
        elif uploaded is not None:
            audio_bytes = uploaded.getvalue()
            filename = uploaded.name or "uploaded_audio.wav"
        elif recorded is not None:
            audio_bytes = recorded.getvalue()
            filename = getattr(recorded, "name", None) or "microphone_recording.wav"
    else:
        uploaded = st.file_uploader(
            "Upload a meeting recording (WAV or MP3)",
            type=["wav", "mp3"],
            help="Supports mono or stereo WAV and MP3 files (auto-resampled to mono 16 kHz).",
            key="meetingai_file_uploader",
        )
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            filename = uploaded.name or "uploaded_audio.wav"

    if audio_bytes is not None and filename is not None:
        size_kb = len(audio_bytes) / 1024.0
        st.caption(f"Loaded audio: `{filename}` ({size_kb:.1f} KB)")
        if audio_bytes:
            st.audio(audio_bytes, format=guess_audio_mime(filename))
        else:
            st.warning(f"Uploaded file `{filename}` is empty (0 bytes).")

    return audio_bytes, filename


def render_visualizations(result: PipelineResult) -> None:
    """Render Waveform (with speaker-turn shading), Spectrogram, and MFCC tabs."""
    if result.features is None:
        return

    st.subheader("Audio Visualizations")
    tab_wave, tab_spec, tab_mfcc = st.tabs(
        [
            "Waveform & Speaker Turns",
            "Log-Power Spectrogram (dB)",
            "MFCC Features",
        ]
    )

    pyplot_kwargs = _stretch_kwargs(st.pyplot)

    with tab_wave:
        wave_title = (
            "Normalized Waveform with Speaker-Turn Shading"
            if result.speaker_turns
            else "Normalized Waveform"
        )
        fig_wave = plot_waveform(
            result.features,
            vad_segments=result.vad_segments,
            speaker_turns=result.speaker_turns,
            title=wave_title,
        )
        try:
            st.pyplot(fig_wave, **pyplot_kwargs)
        finally:
            plt.close(fig_wave)

    with tab_spec:
        fig_spec = plot_spectrogram(
            result.features,
            title="Log-Power Spectrogram (dB)",
        )
        try:
            st.pyplot(fig_spec, **pyplot_kwargs)
        finally:
            plt.close(fig_spec)

    with tab_mfcc:
        fig_mfcc = plot_mfcc(
            result.features,
            title="MFCC Features (13 Coefficients)",
        )
        try:
            st.pyplot(fig_mfcc, **pyplot_kwargs)
        finally:
            plt.close(fig_mfcc)


def render_transcript_panel(result: PipelineResult, source_name: str) -> None:
    """Render searchable, filterable chronological transcript and TXT/JSON export buttons."""
    exports = build_export_payloads(result, source_name=source_name)
    txt_name, txt_content, txt_mime = exports["txt"]
    json_name, json_content, json_mime = exports["json"]
    dl_kwargs = _stretch_kwargs(st.download_button)

    header_col, exp_txt_col, exp_json_col = st.columns([3.2, 1.0, 1.0])
    with header_col:
        st.subheader("Meeting Transcript")
    with exp_txt_col:
        st.download_button(
            label="Export TXT",
            data=txt_content,
            file_name=txt_name,
            mime=txt_mime,
            key="meetingai_export_txt",
            **dl_kwargs,
        )
    with exp_json_col:
        st.download_button(
            label="Export JSON",
            data=json_content,
            file_name=json_name,
            mime=json_mime,
            key="meetingai_export_json",
            **dl_kwargs,
        )

    speakers, languages = collect_filter_options(result)

    f_col1, f_col2, f_col3, f_col4 = st.columns([2.4, 1.3, 1.4, 0.9])
    with f_col1:
        search_query = st.text_input(
            "Keyword Search",
            value="",
            placeholder="Search spoken words or phrases...",
            key="meetingai_search_query",
        )
    with f_col2:
        speaker_choice = st.selectbox(
            "Filter by Speaker",
            options=["All Speakers", *speakers],
            key="meetingai_speaker_filter",
        )
    with f_col3:
        lang_display_map = {"All Languages": None}
        for code, display in languages:
            lang_display_map[display] = code
        lang_choice = st.selectbox(
            "Filter by Detected Language",
            options=list(lang_display_map.keys()),
            key="meetingai_language_filter",
        )
    with f_col4:
        st.write("")
        case_sensitive = st.checkbox(
            "Match case",
            value=False,
            key="meetingai_case_sensitive",
        )

    filtered_entries = result.search(
        query=search_query,
        speaker=None if speaker_choice == "All Speakers" else speaker_choice,
        language=lang_display_map[lang_choice],
        case_sensitive=case_sensitive,
    )
    rows = build_transcript_rows(filtered_entries)

    st.caption(
        f"Showing **{len(rows)}** of **{len(result.transcript)}** transcript segment(s) "
        "in chronological order."
    )

    if not rows:
        st.info("No transcript segments match your current search or filter criteria.")
        return

    for row in rows:
        color = speaker_color_for(row["speaker"], ordered_speakers=speakers)
        highlighted_text = highlight_search_html(
            row["text"],
            query=search_query,
            case_sensitive=case_sensitive,
        )
        card_html = (
            f"<div class='meetingai-entry' style='border-left-color: {color};'>"
            "<div class='meetingai-entry-header'>"
            f"<span class='meetingai-speaker-pill' style='background-color: {color};'>"
            f"{html.escape(row['speaker'])}</span>"
            f"<span class='meetingai-time-badge'>{html.escape(row['timerange'])}</span>"
            f"<span class='meetingai-lang-badge'>{html.escape(row['language_badge'])}</span>"
            "</div>"
            f"<p class='meetingai-entry-text' dir='auto'>{highlighted_text}</p>"
            "</div>"
        )
        st.markdown(card_html, unsafe_allow_html=True)


def render_result_view(
    result: PipelineResult,
    source_name: str = "meeting",
) -> None:
    """Render `ok`, `no_speech`, and `error` `PipelineResult` states gracefully."""
    if result.status == "error":
        st.error(
            f"Could not process audio: {result.error_message or 'Unknown error.'}"
        )
        st.caption(
            "Verify that the uploaded file is a valid, non-empty WAV or MP3 recording "
            "(and that your fine-tuned checkpoint path/repo is accessible if using Fine-Tuned mode)."
        )
        return

    metrics = build_summary_metrics(result)

    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Audio Duration", metrics["duration_label"])
    kpi_cols[1].metric("Processing Time", metrics["runtime_label"])
    kpi_cols[2].metric("Speakers Found", metrics["speakers_label"])
    kpi_cols[3].metric("Transcript Segments", str(metrics["segments_count"]))
    detected_langs = metrics["languages"]
    kpi_cols[4].metric(
        "Detected Languages",
        str(len(detected_langs)) if detected_langs else "0",
        help=", ".join(detected_langs) if detected_langs else "None detected",
    )

    if result.status == "no_speech":
        st.info(
            "No speech detected in this recording. The audio may be silent or below the "
            "active energy VAD threshold. You can inspect the acoustic plots below or "
            "lower the threshold under **Advanced VAD Settings**."
        )
        for warning in result.warnings:
            if warning != SIMULTANEOUS_SPEECH_WARNING:
                st.caption(f"Note: {warning}")
        render_visualizations(result)
        st.info(SIMULTANEOUS_SPEECH_NOTE)
        return

    # Show any non-redundant backend warnings (e.g. clamped speaker count k)
    extra_warnings = [w for w in result.warnings if w != SIMULTANEOUS_SPEECH_WARNING]
    for warning in extra_warnings:
        st.warning(warning)

    render_visualizations(result)
    st.divider()
    render_transcript_panel(result, source_name=source_name)
    st.divider()
    st.info(SIMULTANEOUS_SPEECH_NOTE)


def _reset_transcript_filters() -> None:
    for key in (
        "meetingai_search_query",
        "meetingai_speaker_filter",
        "meetingai_language_filter",
        "meetingai_case_sensitive",
    ):
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the MeetingAI Streamlit application."""
    st.set_page_config(
        page_title="MeetingAI — Intelligent Meeting Assistant",
        page_icon="🎙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    config = load_config()
    (
        num_speakers,
        model_mode,
        checkpoint_input,
        checkpoint_valid,
        _checkpoint_msg,
        vad_config,
    ) = render_sidebar(config)

    st.markdown(
        """
        <div class="meetingai-hero">
            <h1>🎙️ MeetingAI: Intelligent Meeting Assistant</h1>
            <p>
                End-to-end speech recognition (Whisper baseline, AMI fine-tuned &amp; automatic
                multilingual), ECAPA-TDNN + K-Means speaker diarization, acoustic feature
                visualization, real-time transcript search, and TXT/JSON export.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    audio_bytes, filename = render_audio_input()

    run_disabled = audio_bytes is None or (
        model_mode == "finetuned" and not checkpoint_valid
    )

    action_col, hint_col = st.columns([1.4, 3.6])
    with action_col:
        run_clicked = st.button(
            "Run MeetingAI Analysis",
            type="primary",
            disabled=run_disabled,
            key="meetingai_run_button",
            **_stretch_kwargs(st.button),
        )
    with hint_col:
        if audio_bytes is None:
            st.caption("Upload a WAV/MP3 recording or record from the microphone to begin.")
        elif model_mode == "finetuned" and not checkpoint_valid:
            st.caption("Provide a valid fine-tuned checkpoint path or HF Hub repo ID in the sidebar.")
        else:
            st.caption(
                f"Ready: **{filename}** · Mode: `{model_mode}` · Speakers: `k = {num_speakers}`"
            )

    if run_clicked and audio_bytes is not None and filename is not None:
        pipeline = get_pipeline()
        progress_bar = st.progress(0)
        status_placeholder = st.empty()

        def _on_progress(stage: str, progress: float) -> None:
            pct = min(100, max(0, int(round(progress * 100))))
            progress_bar.progress(pct)
            status_placeholder.caption(f"{format_stage_label(stage)} ({pct}%)")

        result = execute_pipeline_on_bytes(
            pipeline=pipeline,
            audio_bytes=audio_bytes,
            filename=filename,
            num_speakers=num_speakers,
            model_mode=model_mode,
            finetuned_checkpoint=checkpoint_input if model_mode == "finetuned" else None,
            vad_config=vad_config,
            extract_features=True,
            progress_callback=_on_progress,
        )

        progress_bar.empty()
        status_placeholder.empty()

        audio_digest = hashlib.sha256(audio_bytes).hexdigest()[:12]
        st.session_state["meetingai_last_result"] = result
        st.session_state["meetingai_last_source"] = filename
        st.session_state["meetingai_last_digest"] = audio_digest
        _reset_transcript_filters()

    last_result: PipelineResult | None = st.session_state.get("meetingai_last_result")
    last_source: str = st.session_state.get("meetingai_last_source", "meeting.wav")

    if last_result is not None:
        st.divider()
        render_result_view(last_result, source_name=last_source)
    else:
        st.info(SIMULTANEOUS_SPEECH_NOTE)


if __name__ == "__main__":
    main()
