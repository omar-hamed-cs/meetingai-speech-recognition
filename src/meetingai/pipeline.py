"""Public GUI & CLI integration entry point (`MeetingAIPipeline` and `process_meeting`)."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any

from meetingai.alignment import align_transcript_to_speakers
from meetingai.asr import ASRBackend, WhisperASR
from meetingai.audio import extract_audio_features, load_audio
from meetingai.config import MeetingAIConfig, load_config
from meetingai.diarization import SpeakerDiarizer, SpeakerEmbedder
from meetingai.schemas import (
    AudioSource,
    InvalidAudioError,
    ModelMode,
    PipelineRequest,
    PipelineResult,
    ProgressCallback,
    VADConfig,
)
from meetingai.vad import detect_speech_segments

logger = logging.getLogger(__name__)


def _notify(callback: ProgressCallback | None, stage: str, progress: float) -> None:
    if callback is not None:
        callback(stage, max(0.0, min(1.0, float(progress))))


class MeetingAIPipeline:
    """Reusable end-to-end MeetingAI backend with lazy model caching across calls."""

    def __init__(
        self,
        config: MeetingAIConfig | None = None,
        asr_backend: ASRBackend | None = None,
        embedder: SpeakerEmbedder | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or load_config()
        self._device = device
        self._injected_asr = asr_backend
        self._asr_cache: dict[tuple[str, str | None], ASRBackend] = {}
        self._diarizer = SpeakerDiarizer(
            config=self.config.diarization,
            embedder=embedder,
            device=device,
        )

    def _resolve_model_id(
        self,
        model_mode: ModelMode,
        finetuned_checkpoint: str | Path | None,
    ) -> str:
        if self._injected_asr is not None:
            return self._injected_asr.model_id
        if model_mode == "baseline":
            return self.config.asr.baseline_model_id
        if model_mode == "multilingual":
            return self.config.asr.multilingual_model_id
        ckpt = finetuned_checkpoint or self.config.asr.finetuned_checkpoint
        if not ckpt:
            raise ValueError(
                "No fine-tuned checkpoint provided. Pass `finetuned_checkpoint` or "
                "set `asr.finetuned_checkpoint` in config."
            )
        return str(ckpt)

    def _get_asr(
        self,
        model_mode: ModelMode,
        finetuned_checkpoint: str | Path | None,
    ) -> ASRBackend:
        if self._injected_asr is not None:
            return self._injected_asr

        resolved_ckpt = (
            str(finetuned_checkpoint or self.config.asr.finetuned_checkpoint)
            if model_mode == "finetuned"
            else None
        )
        cache_key = (model_mode, resolved_ckpt)
        if cache_key not in self._asr_cache:
            self._asr_cache[cache_key] = WhisperASR(
                model_mode=model_mode,
                config=self.config.asr,
                finetuned_checkpoint=resolved_ckpt,
                device=self._device,
            )
        return self._asr_cache[cache_key]

    def run(self, request: PipelineRequest) -> PipelineResult:
        """Execute audio loading, VAD, features, ASR, diarization, and alignment."""
        t_total_start = time.perf_counter()
        stage_timings: dict[str, float] = {}
        warnings_list: list[str] = []

        # Validate model resolution upfront for finetuned mode so misconfig fails cleanly
        try:
            resolved_model_id = self._resolve_model_id(
                request.model_mode, request.finetuned_checkpoint
            )
        except ValueError as exc:
            return PipelineResult(
                status="error",
                error_message=str(exc),
                metadata={
                    "model_mode": request.model_mode,
                    "num_speakers_requested": request.num_speakers,
                    "processing_time_sec": round(time.perf_counter() - t_total_start, 4),
                    "stage_timings": stage_timings,
                },
            )

        # 1. Load, convert to mono 16 kHz, normalize
        _notify(request.progress_callback, "loading_audio", 0.05)
        t0 = time.perf_counter()
        try:
            loaded = load_audio(request.audio_source, config=self.config.audio)
        except InvalidAudioError as exc:
            logger.warning("Invalid audio rejected: %s", exc)
            return PipelineResult(
                status="error",
                error_message=str(exc),
                metadata={
                    "model_mode": request.model_mode,
                    "model_id": resolved_model_id,
                    "num_speakers_requested": request.num_speakers,
                    "processing_time_sec": round(time.perf_counter() - t_total_start, 4),
                    "stage_timings": stage_timings,
                },
            )
        stage_timings["load_audio"] = round(time.perf_counter() - t0, 4)

        base_metadata: dict[str, Any] = {
            "source": loaded.source_label,
            "duration_sec": round(loaded.duration_sec, 4),
            "sample_rate": loaded.sample_rate,
            "original_sample_rate": loaded.original_sample_rate,
            "original_channels": loaded.original_channels,
            "model_mode": request.model_mode,
            "model_id": resolved_model_id,
            "num_speakers_requested": request.num_speakers,
            "num_speakers_found": 0,
        }

        # 2. Energy-based VAD + <=30s chunking
        _notify(request.progress_callback, "vad", 0.20)
        vad_cfg = request.vad_config or self.config.vad
        t0 = time.perf_counter()
        vad_result = detect_speech_segments(
            samples=loaded.samples,
            sample_rate=loaded.sample_rate,
            config=vad_cfg,
        )
        stage_timings["vad"] = round(time.perf_counter() - t0, 4)

        # 3. Acoustic features for GUI visualization (populated even on silent audio)
        features = None
        if request.extract_features:
            _notify(request.progress_callback, "features", 0.30)
            t0 = time.perf_counter()
            features = extract_audio_features(
                samples=loaded.samples,
                sample_rate=loaded.sample_rate,
                config=self.config.audio,
                frame_energies=vad_result.frame_energies,
                frame_times=vad_result.frame_times,
                vad_threshold_used=vad_result.threshold_used,
            )
            stage_timings["features"] = round(time.perf_counter() - t0, 4)

        # Graceful empty-speech handling
        if loaded.is_silent or not vad_result.segments:
            _notify(request.progress_callback, "done", 1.0)
            base_metadata["processing_time_sec"] = round(
                time.perf_counter() - t_total_start, 4
            )
            base_metadata["stage_timings"] = stage_timings
            return PipelineResult(
                status="no_speech",
                error_message=None,
                metadata=base_metadata,
                features=features,
                vad_segments=[],
                speaker_turns=[],
                transcript=[],
                warnings=["No speech detected in the recording."],
            )

        # 4. Whisper ASR (baseline / fine-tuned / multilingual)
        _notify(request.progress_callback, "asr", 0.50)
        t0 = time.perf_counter()
        asr_backend = self._get_asr(request.model_mode, request.finetuned_checkpoint)
        asr_chunks = asr_backend.transcribe_segments(
            samples=loaded.samples,
            sample_rate=loaded.sample_rate,
            segments=vad_result.segments,
        )
        stage_timings["asr"] = round(time.perf_counter() - t0, 4)

        # 5. Speaker diarization (frozen ECAPA-TDNN + K-Means)
        _notify(request.progress_callback, "diarization", 0.80)
        t0 = time.perf_counter()
        diar_result = self._diarizer.diarize(
            samples=loaded.samples,
            sample_rate=loaded.sample_rate,
            vad_segments=vad_result.segments,
            num_speakers=request.num_speakers,
        )
        stage_timings["diarization"] = round(time.perf_counter() - t0, 4)
        warnings_list.extend(diar_result.warnings)
        base_metadata["num_speakers_found"] = diar_result.num_speakers_found

        # 6. Timestamp-overlap transcript-to-speaker alignment
        _notify(request.progress_callback, "alignment", 0.92)
        t0 = time.perf_counter()
        transcript_entries, align_warnings = align_transcript_to_speakers(
            asr_chunks=asr_chunks,
            speaker_turns=diar_result.turns,
            include_overlap_warning=True,
        )
        stage_timings["alignment"] = round(time.perf_counter() - t0, 4)
        warnings_list.extend(align_warnings)

        base_metadata["processing_time_sec"] = round(
            time.perf_counter() - t_total_start, 4
        )
        base_metadata["stage_timings"] = stage_timings
        _notify(request.progress_callback, "done", 1.0)

        if not transcript_entries:
            warnings_list.append(
                "Speech activity was detected, but ASR produced no transcribable text."
            )
            return PipelineResult(
                status="no_speech",
                error_message=None,
                metadata=base_metadata,
                features=features,
                vad_segments=vad_result.segments,
                speaker_turns=diar_result.turns,
                transcript=[],
                warnings=warnings_list,
            )

        return PipelineResult(
            status="ok",
            error_message=None,
            metadata=base_metadata,
            features=features,
            vad_segments=vad_result.segments,
            speaker_turns=diar_result.turns,
            transcript=transcript_entries,
            warnings=warnings_list,
        )


def process_meeting(
    audio_source: AudioSource,
    num_speakers: int = 2,
    model_mode: ModelMode = "finetuned",
    finetuned_checkpoint: str | Path | None = None,
    vad_config: VADConfig | None = None,
    extract_features: bool = True,
    progress_callback: ProgressCallback | None = None,
    config: MeetingAIConfig | None = None,
    asr_backend: ASRBackend | None = None,
    embedder: SpeakerEmbedder | None = None,
    device: str | None = None,
) -> PipelineResult:
    """Stateless convenience entry point for running MeetingAI on one recording."""
    request = PipelineRequest(
        audio_source=audio_source,
        num_speakers=num_speakers,
        model_mode=model_mode,
        finetuned_checkpoint=finetuned_checkpoint,
        vad_config=vad_config,
        extract_features=extract_features,
        progress_callback=progress_callback,
    )
    pipeline = MeetingAIPipeline(
        config=config,
        asr_backend=asr_backend,
        embedder=embedder,
        device=device,
    )
    return pipeline.run(request)
