"""Phase 2 offline unit tests: audio, VAD, ASR dedup/lang, diarization, alignment, viz, pipeline."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

from matplotlib.figure import Figure
import numpy as np
import pytest
import soundfile as sf

from meetingai.alignment import SIMULTANEOUS_SPEECH_WARNING, align_transcript_to_speakers
from meetingai.asr import (
    ASRChunkResult,
    language_name_from_code,
    remove_boundary_duplicates,
    select_chunk_language,
)
from meetingai.audio import extract_audio_features, load_audio
from meetingai.config import AudioConfig, DiarizationConfig, load_config
from meetingai.diarization import (
    SpeakerDiarizer,
    cluster_embeddings,
    windows_to_speaker_turns,
)
from meetingai.pipeline import MeetingAIPipeline
from meetingai.schemas import (
    InvalidAudioError,
    ModelMode,
    PipelineRequest,
    SpeakerTurn,
    TimeSegment,
    VADConfig,
)
from meetingai.vad import detect_speech_segments
from meetingai.viz import plot_mfcc, plot_spectrogram, plot_waveform


def _make_tone(duration_sec: float, freq_hz: float = 440.0, sr: int = 16000, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _make_silence(duration_sec: float, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(round(duration_sec * sr)), dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Audio loading, normalization, silence safety, invalid audio & features
# ---------------------------------------------------------------------------


def test_audio_load_stereo_resample_normalize_and_features(tmp_path: Path) -> None:
    sr_in = 44100
    t = np.arange(sr_in * 2, dtype=np.float32) / float(sr_in)
    ch1 = 0.2 * np.sin(2.0 * np.pi * 300.0 * t)
    ch2 = 0.2 * np.sin(2.0 * np.pi * 600.0 * t)
    stereo = np.stack([ch1, ch2], axis=1)

    wav_path = tmp_path / "stereo_44k.wav"
    sf.write(str(wav_path), stereo, sr_in)

    loaded = load_audio(wav_path)
    assert loaded.sample_rate == 16000
    assert loaded.original_sample_rate == 44100
    assert loaded.original_channels == 2
    assert loaded.samples.ndim == 1
    assert loaded.is_silent is False
    assert loaded.duration_sec == pytest.approx(2.0, abs=0.01)
    assert float(np.max(np.abs(loaded.samples))) == pytest.approx(1.0, abs=1e-4)

    cfg = AudioConfig(n_fft=512, hop_length=160, n_mfcc=13, waveform_preview_points=500)
    feats = extract_audio_features(loaded.samples, sample_rate=loaded.sample_rate, config=cfg)
    assert feats.waveform_preview.shape == (500,)
    assert feats.waveform_times.shape == (500,)
    assert feats.spectrogram_db.shape[0] == 512 // 2 + 1
    assert feats.mfcc.shape[0] == 13
    assert np.all(np.isfinite(feats.spectrogram_db))
    assert np.all(np.isfinite(feats.mfcc))


def test_audio_microphone_tuple_and_silence_safety() -> None:
    # All-zero silent recording must not divide by zero or produce NaN
    silent = np.zeros(16000 * 2, dtype=np.float32)
    loaded = load_audio((silent, 16000))
    assert loaded.is_silent is True
    assert loaded.source_label == "microphone"
    assert np.all(loaded.samples == 0.0)
    assert np.all(np.isfinite(loaded.samples))

    feats = extract_audio_features(loaded.samples, sample_rate=16000)
    assert np.all(np.isfinite(feats.spectrogram_db))
    assert np.all(np.isfinite(feats.mfcc))


def test_audio_invalid_inputs_raise_invalid_audio_error(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(InvalidAudioError):
        load_audio(tmp_path / "does_not_exist.wav")

    # Empty 0-byte file
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    with pytest.raises(InvalidAudioError):
        load_audio(empty_wav)

    # Unsupported extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not audio", encoding="utf-8")
    with pytest.raises(InvalidAudioError):
        load_audio(txt_file)

    # Corrupt WAV bytes
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFF\x00\x00\x00\x00NOT_A_VALID_WAV_STREAM")
    with pytest.raises(InvalidAudioError):
        load_audio(corrupt_wav)

    # NaN microphone samples and invalid sample rate
    with pytest.raises(InvalidAudioError):
        load_audio((np.array([0.1, np.nan, 0.2], dtype=np.float32), 16000))
    with pytest.raises(InvalidAudioError):
        load_audio((np.zeros(1600, dtype=np.float32), 0))


# ---------------------------------------------------------------------------
# 2. Energy-based VAD: timestamps, click filtering, merging & >30s splitting
# ---------------------------------------------------------------------------


def test_energy_vad_timestamps_merging_and_silence() -> None:
    sr = 16000
    # Layout:
    # [0.0, 1.0] silence
    # [1.0, 1.02] 20ms click -> should be discarded
    # [1.02, 2.0] silence
    # [2.0, 3.0] speech burst 1
    # [3.0, 3.3] 0.3s gap (<= merge_gap_sec=0.5) -> should merge with burst 2
    # [3.3, 4.5] speech burst 2
    # [4.5, 6.0] 1.5s silence (> merge_gap_sec)
    # [6.0, 7.5] speech burst 3
    # [7.5, 8.5] silence
    signal = np.concatenate(
        [
            _make_silence(1.0, sr),
            _make_tone(0.02, 800.0, sr, amp=0.8),
            _make_silence(0.98, sr),
            _make_tone(1.0, 300.0, sr, amp=0.6),
            _make_silence(0.3, sr),
            _make_tone(1.2, 350.0, sr, amp=0.6),
            _make_silence(1.5, sr),
            _make_tone(1.5, 400.0, sr, amp=0.6),
            _make_silence(1.0, sr),
        ]
    )

    cfg = VADConfig(
        threshold_mode="adaptive",
        merge_gap_sec=0.5,
        hangover_sec=0.1,
        min_speech_sec=0.25,
    )
    res = detect_speech_segments(signal, sample_rate=sr, config=cfg)

    assert len(res.segments) == 2
    assert res.segments[0].start == pytest.approx(1.9, abs=0.15)
    assert res.segments[0].end == pytest.approx(4.6, abs=0.15)
    assert res.segments[1].start == pytest.approx(5.9, abs=0.15)
    assert res.segments[1].end == pytest.approx(7.6, abs=0.15)

    # Fixed threshold mode & pure silence
    fixed_cfg = VADConfig(threshold_mode="fixed", energy_threshold=0.05)
    fixed_res = detect_speech_segments(signal, sample_rate=sr, config=fixed_cfg)
    assert len(fixed_res.segments) == 2

    silent_res = detect_speech_segments(_make_silence(3.0, sr), sample_rate=sr, config=cfg)
    assert silent_res.segments == []


def test_energy_vad_splits_over_30s_at_valley_and_forced_overlap() -> None:
    sr = 16000
    # Case A: 38s speech with a quiet 0.25s valley centered at t = 25.0s
    # (0.25s < merge_gap_sec=0.5 so raw VAD merges it into a single 38s segment,
    # then >30s splitter cuts right at the 25.0s valley!)
    sig_valley = np.concatenate(
        [
            _make_tone(24.85, 300.0, sr, amp=0.7),
            _make_tone(0.30, 300.0, sr, amp=0.01),  # quiet valley in [24.85, 25.15]
            _make_tone(12.85, 300.0, sr, amp=0.7),
        ]
    )
    cfg = VADConfig(merge_gap_sec=0.5, max_chunk_sec=30.0, split_search_start_sec=22.0)
    res_valley = detect_speech_segments(sig_valley, sample_rate=sr, config=cfg)
    assert len(res_valley.segments) == 2
    assert all(seg.duration <= 30.0 + 1e-5 for seg in res_valley.segments)
    assert res_valley.segments[0].start == pytest.approx(0.0, abs=0.05)
    assert res_valley.segments[0].end == pytest.approx(25.0, abs=0.35)
    # Quiet valley split requires zero overlap
    assert res_valley.segments[1].start == pytest.approx(res_valley.segments[0].end, abs=1e-4)
    assert res_valley.segments[1].end == pytest.approx(38.0, abs=0.05)

    # Case B: 38s continuous loud tone with NO quiet valley -> forced 0.4s overlap split
    sig_continuous = _make_tone(38.0, 320.0, sr, amp=0.7)
    res_cont = detect_speech_segments(sig_continuous, sample_rate=sr, config=cfg)
    assert len(res_cont.segments) == 2
    assert all(seg.duration <= 30.0 + 1e-5 for seg in res_cont.segments)
    overlap = res_cont.segments[0].overlap_duration(res_cont.segments[1])
    assert overlap == pytest.approx(cfg.forced_split_overlap_sec, abs=0.05)
    assert res_cont.segments[-1].end == pytest.approx(38.0, abs=0.05)


# ---------------------------------------------------------------------------
# 3. ASR chunk-boundary duplicate removal & Sec. 8 multilingual fallback
# ---------------------------------------------------------------------------


def test_remove_boundary_duplicates_overlapping_and_adjacent() -> None:
    chunks = [
        ASRChunkResult(start=0.0, end=25.0, text="We designed the remote control,"),
        # Overlapping chunk repeats "remote control" with different casing/punctuation
        ASRChunkResult(start=24.6, end=30.0, text="Remote control with an LCD screen."),
        # Adjacent non-overlapping chunk starts with single repeated word ("screen") -> preserved
        ASRChunkResult(start=31.0, end=33.0, text="Screen brightness is high."),
        # Adjacent non-overlapping chunk repeats 2-gram ("is high") -> trimmed
        ASRChunkResult(start=33.5, end=36.0, text="Is high enough for users."),
    ]
    cleaned = remove_boundary_duplicates(chunks, max_ngram=8)
    assert len(cleaned) == 4
    assert cleaned[0].text == "We designed the remote control,"
    assert cleaned[1].text == "with an LCD screen."
    # Proportional start-time adjustment eliminates overlap with chunk 0
    assert cleaned[1].start >= cleaned[0].end
    assert cleaned[1].start < cleaned[1].end
    assert cleaned[2].text == "Screen brightness is high."
    assert cleaned[3].text == "enough for users."
    assert cleaned[3].start > 33.5


def test_multilingual_short_chunk_confidence_fallback() -> None:
    # High-confidence English chunk updates context
    lang1, prev1 = select_chunk_language("en", 0.94, chunk_duration_sec=2.5, previous_high_conf_lang=None)
    assert lang1 == "en" and prev1 == "en"

    # Short 0.6s filler misdetected as Welsh with low confidence (0.31) -> falls back to "en"
    lang2, prev2 = select_chunk_language("cy", 0.31, chunk_duration_sec=0.6, previous_high_conf_lang=prev1)
    assert lang2 == "en" and prev2 == "en"

    # Code-switching to Arabic on a 2.0s high-confidence chunk -> switches cleanly to "ar"
    lang3, prev3 = select_chunk_language("ar", 0.91, chunk_duration_sec=2.0, previous_high_conf_lang=prev2)
    assert lang3 == "ar" and prev3 == "ar"
    assert language_name_from_code("ar") == "Arabic"


# ---------------------------------------------------------------------------
# 4. K-Means speaker diarization, turn merging & small-speech k clamping
# ---------------------------------------------------------------------------


class _FakeSpeakerEmbedder:
    """Offline deterministic embedder assigning distinct embedding clusters by tone frequency."""

    def __init__(self, rng_seed: int = 0) -> None:
        self.rng = np.random.default_rng(rng_seed)
        self.prototypes = {
            0: np.array([1.0, 0.0, 0.0, 0.2, -0.3, 0.1, 0.4, -0.1], dtype=np.float32),
            1: np.array([0.0, 1.0, 0.0, -0.4, 0.5, 0.2, -0.1, 0.3], dtype=np.float32),
            2: np.array([0.0, 0.0, 1.0, 0.3, 0.2, -0.6, 0.2, 0.5], dtype=np.float32),
        }

    def embed_batch(self, waveforms: Sequence[np.ndarray], sample_rate: int = 16000) -> np.ndarray:
        embs = []
        for wav in waveforms:
            # Estimate dominant frequency via FFT peak to map cleanly to synthetic speaker 0/1/2
            spec = np.abs(np.fft.rfft(wav))
            freqs = np.fft.rfftfreq(wav.size, d=1.0 / sample_rate)
            peak_hz = float(freqs[int(np.argmax(spec))]) if spec.size > 0 else 200.0
            if peak_hz < 300.0:
                spk = 0
            elif peak_hz < 500.0:
                spk = 1
            else:
                spk = 2
            noise = self.rng.normal(0.0, 0.02, size=8).astype(np.float32)
            embs.append(self.prototypes[spk] + noise)
        return np.vstack(embs)


def test_diarization_kmeans_three_speakers_and_turn_merging() -> None:
    sr = 16000
    # Speaker A (200 Hz): [0.0, 4.0], Speaker B (400 Hz): [5.0, 9.0], Speaker C (700 Hz): [10.0, 14.0]
    signal = np.concatenate(
        [
            _make_tone(4.0, 200.0, sr),
            _make_silence(1.0, sr),
            _make_tone(4.0, 400.0, sr),
            _make_silence(1.0, sr),
            _make_tone(4.0, 700.0, sr),
        ]
    )
    vad_segs = [
        TimeSegment(0.0, 4.0),
        TimeSegment(5.0, 9.0),
        TimeSegment(10.0, 14.0),
    ]

    diarizer = SpeakerDiarizer(
        config=DiarizationConfig(),
        embedder=_FakeSpeakerEmbedder(),
    )
    res = diarizer.diarize(signal, sample_rate=sr, vad_segments=vad_segs, num_speakers=3)

    assert res.num_speakers_found == 3
    assert len(res.turns) == 3
    assert [t.speaker for t in res.turns] == ["Speaker 1", "Speaker 2", "Speaker 3"]
    assert res.turns[0].start == pytest.approx(0.0, abs=0.1)
    assert res.turns[0].end == pytest.approx(4.0, abs=0.15)
    assert res.turns[1].start == pytest.approx(5.0, abs=0.15)
    assert res.turns[2].end == pytest.approx(14.0, abs=0.15)


def test_diarization_clamps_k_when_too_few_windows() -> None:
    single_emb = np.array([[1.0, 0.0, 0.0, 0.5]], dtype=np.float32)
    labels, found, warns = cluster_embeddings(single_emb, num_speakers=4)
    assert found == 1
    assert labels.tolist() == [0]
    assert any("reduced speaker clusters" in w for w in warns)

    # Adjacent same-speaker turns within merge_gap_sec merge cleanly
    windows = [TimeSegment(0.0, 1.5), TimeSegment(1.7, 3.2)]
    turns = windows_to_speaker_turns(
        windows,
        labels=[0, 0],
        config=DiarizationConfig(merge_gap_sec=0.3),
    )
    assert len(turns) == 1
    assert turns[0].speaker == "Speaker 1"
    assert turns[0].start == pytest.approx(0.0, abs=0.1)
    assert turns[0].end == pytest.approx(3.2, abs=0.1)


# ---------------------------------------------------------------------------
# 5. Alignment, end-to-end Pipeline (ok / no_speech / error), and viz.py
# ---------------------------------------------------------------------------


def test_alignment_multi_turn_splitting_and_chronological_order() -> None:
    turns = [
        SpeakerTurn("Speaker 1", 0.0, 5.0),
        SpeakerTurn("Speaker 2", 5.0, 10.0),
    ]
    # Deliberately provide chunks out of order to verify strict chronological sorting
    chunks = [
        ASRChunkResult(start=10.5, end=12.0, text="Final remark."),
        ASRChunkResult(
            start=0.0,
            end=10.0,
            text="Hello everyone, let's begin the meeting. Thanks, I have the slides ready.",
        ),
    ]
    entries, warns = align_transcript_to_speakers(chunks, turns)
    assert SIMULTANEOUS_SPEECH_WARNING in warns
    assert len(entries) == 3
    assert [e.id for e in entries] == [1, 2, 3]
    assert entries[0].speaker == "Speaker 1"
    assert "begin the meeting" in entries[0].text
    assert entries[1].speaker == "Speaker 2"
    assert "slides ready" in entries[1].text
    assert entries[0].start <= entries[1].start <= entries[2].start


class _FakeASRBackend:
    """Offline mock ASR backend returning deterministic English or multilingual chunks."""

    def __init__(self, mode: ModelMode = "baseline") -> None:
        self.model_mode: ModelMode = mode
        self.model_id = f"mock/{mode}"
        self.call_count = 0

    def transcribe_segments(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: Sequence[TimeSegment],
    ) -> list[ASRChunkResult]:
        self.call_count += 1
        out: list[ASRChunkResult] = []
        for idx, seg in enumerate(segments):
            if self.model_mode == "multilingual" and idx % 2 == 1:
                out.append(
                    ASRChunkResult(
                        start=seg.start,
                        end=seg.end,
                        text="مرحبا بالجميع في الاجتماع.",
                        language="ar",
                        language_name="Arabic",
                        language_confidence=0.95,
                    )
                )
            else:
                out.append(
                    ASRChunkResult(
                        start=seg.start,
                        end=seg.end,
                        text=f"Utterance number {idx + 1} from meeting audio.",
                        language="en",
                        language_name="English",
                        language_confidence=0.98 if self.model_mode == "multilingual" else None,
                    )
                )
        return out


def test_pipeline_end_to_end_ok_no_speech_error_and_viz(tmp_path: Path) -> None:
    sr = 16000
    # Build synthetic 2-speaker meeting WAV
    meeting_audio = np.concatenate(
        [
            _make_silence(0.5, sr),
            _make_tone(3.0, 220.0, sr, amp=0.6),
            _make_silence(1.0, sr),
            _make_tone(3.0, 420.0, sr, amp=0.6),
            _make_silence(0.5, sr),
        ]
    )
    wav_path = tmp_path / "meeting.wav"
    sf.write(str(wav_path), meeting_audio, sr)

    progress_events: list[tuple[str, float]] = []
    fake_asr = _FakeASRBackend(mode="multilingual")
    pipeline = MeetingAIPipeline(
        config=load_config(),
        asr_backend=fake_asr,
        embedder=_FakeSpeakerEmbedder(),
    )

    # 1. Happy path ("ok") with multilingual mock backend
    res = pipeline.run(
        PipelineRequest(
            audio_source=wav_path,
            num_speakers=2,
            model_mode="multilingual",
            extract_features=True,
            progress_callback=lambda stage, pct: progress_events.append((stage, pct)),
        )
    )
    assert res.status == "ok"
    assert res.error_message is None
    assert res.features is not None
    assert len(res.vad_segments) == 2
    assert len(res.speaker_turns) == 2
    assert len(res.transcript) == 2
    assert res.transcript[0].language == "en"
    assert res.transcript[1].language == "ar"
    assert res.metadata["num_speakers_found"] == 2
    assert "asr" in res.metadata["stage_timings"]
    assert progress_events[-1] == ("done", 1.0)
    assert "[ar]" in res.export_txt()

    # 2. viz.py Matplotlib figures render cleanly in headless mode
    for fig in (
        plot_waveform(res.features, vad_segments=res.vad_segments),
        plot_waveform(res.features, speaker_turns=res.speaker_turns),
        plot_spectrogram(res.features),
        plot_mfcc(res.features),
    ):
        assert isinstance(fig, Figure)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        assert buf.tell() > 1000

    # 3. Silent audio -> status="no_speech" with features still populated and ASR skipped
    calls_before_silence = fake_asr.call_count
    silent_res = pipeline.run(
        PipelineRequest(
            audio_source=(_make_silence(2.0, sr), sr),
            num_speakers=2,
            model_mode="baseline",
            extract_features=True,
        )
    )
    assert silent_res.status == "no_speech"
    assert silent_res.features is not None
    assert silent_res.transcript == []
    assert silent_res.vad_segments == []
    assert fake_asr.call_count == calls_before_silence

    # 4. Invalid audio -> graceful status="error" (never crashes caller)
    err_res = pipeline.run(
        PipelineRequest(
            audio_source=tmp_path / "missing_file.wav",
            num_speakers=2,
            model_mode="baseline",
        )
    )
    assert err_res.status == "error"
    assert err_res.error_message is not None and "does not exist" in err_res.error_message
