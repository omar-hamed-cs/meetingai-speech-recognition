"""Offline GUI unit and headless Streamlit AppTest suite for `app.py`.

All tests run 100% offline with synthetic audio and mocked ASR/diarization backends
(zero model downloads, zero AMI audio downloads).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pytest
import soundfile as sf

# Ensure repository root is importable for `import app`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import app as gui_app  # noqa: E402
from meetingai.asr import ASRChunkResult  # noqa: E402
from meetingai.audio import extract_audio_features  # noqa: E402
from meetingai.config import load_config  # noqa: E402
from meetingai.pipeline import MeetingAIPipeline  # noqa: E402
from meetingai.schemas import (  # noqa: E402
    ModelMode,
    PipelineResult,
    SpeakerTurn,
    TimeSegment,
    TranscriptEntry,
    VADConfig,
)


# ---------------------------------------------------------------------------
# Synthetic audio & mock backend fixtures (100% offline)
# ---------------------------------------------------------------------------


def _make_tone(
    duration_sec: float,
    freq_hz: float,
    sr: int = 16000,
    amp: float = 0.6,
) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV")
    return buf.getvalue()


class _MockASR:
    def __init__(self, mode: ModelMode = "multilingual") -> None:
        self.model_mode: ModelMode = mode
        self.model_id = f"mock/{mode}"

    def transcribe_segments(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: Sequence[TimeSegment],
    ) -> list[ASRChunkResult]:
        out: list[ASRChunkResult] = []
        for idx, seg in enumerate(segments):
            if self.model_mode == "multilingual" and idx % 2 == 1:
                out.append(
                    ASRChunkResult(
                        start=seg.start,
                        end=seg.end,
                        text="أهلاً بكم في اجتماع المشروع.",
                        language="ar",
                        language_name="Arabic",
                        language_confidence=0.94,
                    )
                )
            else:
                out.append(
                    ASRChunkResult(
                        start=seg.start,
                        end=seg.end,
                        text=f"Segment {idx + 1} discussing remote control buttons.",
                        language="en",
                        language_name="English",
                        language_confidence=0.97 if self.model_mode == "multilingual" else None,
                    )
                )
        return out


class _MockEmbedder:
    def embed_batch(
        self,
        waveforms: Sequence[np.ndarray],
        sample_rate: int = 16000,
    ) -> np.ndarray:
        rng = np.random.default_rng(0)
        proto_a = np.array([1.0, 0.0, 0.2, -0.1, 0.3, 0.0, 0.1, -0.2], dtype=np.float32)
        proto_b = np.array([0.0, 1.0, -0.2, 0.4, -0.1, 0.3, -0.2, 0.2], dtype=np.float32)
        rows = []
        for wav in waveforms:
            spec = np.abs(np.fft.rfft(wav))
            freqs = np.fft.rfftfreq(wav.size, d=1.0 / sample_rate)
            peak_hz = float(freqs[int(np.argmax(spec))]) if spec.size > 0 else 220.0
            proto = proto_a if peak_hz < 320.0 else proto_b
            rows.append(proto + rng.normal(0.0, 0.01, size=8).astype(np.float32))
        return np.vstack(rows)


def _build_sample_bilingual_result() -> PipelineResult:
    sr = 16000
    sig = np.concatenate(
        [
            np.zeros(int(0.5 * sr), dtype=np.float32),
            _make_tone(2.5, 220.0, sr),
            np.zeros(int(1.0 * sr), dtype=np.float32),
            _make_tone(2.5, 440.0, sr),
            np.zeros(int(0.5 * sr), dtype=np.float32),
        ]
    )
    feats = extract_audio_features(sig, sample_rate=sr, vad_threshold_used=0.002)
    return PipelineResult(
        status="ok",
        metadata={
            "source": "demo_bilingual.wav",
            "duration_sec": 7.0,
            "processing_time_sec": 1.42,
            "model_mode": "multilingual",
            "model_id": "openai/whisper-small",
            "num_speakers_requested": 2,
            "num_speakers_found": 2,
        },
        features=feats,
        vad_segments=[TimeSegment(0.5, 3.0), TimeSegment(4.0, 6.5)],
        speaker_turns=[
            SpeakerTurn("Speaker 1", 0.5, 3.0),
            SpeakerTurn("Speaker 2", 4.0, 6.5),
        ],
        transcript=[
            TranscriptEntry(
                id=1,
                start=0.5,
                end=3.0,
                speaker="Speaker 1",
                text="Welcome to the remote control design meeting.",
                language="en",
                language_name="English",
                language_confidence=0.98,
            ),
            TranscriptEntry(
                id=2,
                start=4.0,
                end=6.5,
                speaker="Speaker 2",
                text="أهلاً بكم في اجتماع المشروع.",
                language="ar",
                language_name="Arabic",
                language_confidence=0.95,
            ),
        ],
        warnings=[gui_app.SIMULTANEOUS_SPEECH_WARNING],
    )


# ---------------------------------------------------------------------------
# 1. Import, promoted VAD defaults, and mode contract tests
# ---------------------------------------------------------------------------


def test_app_imports_cleanly_and_tuned_vad_defaults_promoted() -> None:
    assert callable(gui_app.main)
    assert callable(gui_app.get_pipeline)
    assert list(gui_app.MODEL_MODE_LABELS.values()) == [
        "baseline",
        "finetuned",
        "multilingual",
    ]

    cfg = load_config()
    default_vad = VADConfig()
    for vad in (cfg.vad, default_vad):
        assert vad.threshold_mode == "adaptive"
        assert vad.adaptive_percentile == pytest.approx(5.0)
        assert vad.adaptive_multiplier == pytest.approx(1.4)
        assert vad.adaptive_min_floor == pytest.approx(0.002)
        assert vad.hangover_sec == pytest.approx(0.25)
        assert vad.min_speech_sec == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# 2. Formatting, highlighting, transcript rows & export helper tests
# ---------------------------------------------------------------------------


def test_gui_formatting_helpers_rows_and_search_highlighting() -> None:
    assert gui_app.format_duration_label(None) == "00:00"
    assert gui_app.format_duration_label(-3.0) == "00:00"
    assert gui_app.format_duration_label(125.0) == "02:05"
    assert gui_app.format_duration_label(3661.0) == "01:01:01"

    assert gui_app.format_runtime_label(None) == "—"
    assert gui_app.format_runtime_label(2.345) == "2.35 s"
    assert "01:05" in gui_app.format_runtime_label(65.0)

    assert "Whisper" in gui_app.format_stage_label("asr")
    assert "custom stage" in gui_app.format_stage_label("custom_stage")

    # Entries provided out of chronological order must be sorted chronologically
    e_late = TranscriptEntry(
        id=2,
        start=65.0,
        end=70.0,
        speaker="Speaker 2",
        text="مرحبا بكم <script>alert(1)</script>",
        language="ar",
        language_name="Arabic",
        language_confidence=0.95,
    )
    e_early = TranscriptEntry(
        id=1,
        start=2.0,
        end=5.0,
        speaker="Speaker 1",
        text="Remote control prototype",
        language="en",
        language_name="English",
        language_confidence=None,
    )
    rows = gui_app.build_transcript_rows([e_late, e_early])
    assert [r["id"] for r in rows] == [1, 2]
    assert rows[0]["timerange"] == "00:02 - 00:05"
    assert rows[0]["language_badge"] == "English (en)"
    assert rows[1]["timerange"] == "01:05 - 01:10"
    assert rows[1]["language_badge"] == "Arabic (ar) · 95%"

    # HTML escaping + case-insensitive & case-sensitive highlighting
    hl_ci = gui_app.highlight_search_html("Remote <control> REMOTE", "remote", case_sensitive=False)
    assert "<script>" not in hl_ci
    assert "&lt;control&gt;" in hl_ci
    assert hl_ci.count("<mark class='meetingai-hl'>") == 2

    hl_cs = gui_app.highlight_search_html("Remote control REMOTE", "REMOTE", case_sensitive=True)
    assert hl_cs.count("<mark class='meetingai-hl'>") == 1

    hl_xss = gui_app.highlight_search_html("<script>bad</script>", "bad")
    assert "<script>" not in hl_xss
    assert "&lt;script&gt;<mark class='meetingai-hl'>bad</mark>&lt;/script&gt;" == hl_xss


def test_export_payloads_summary_metrics_and_filter_options() -> None:
    res = _build_sample_bilingual_result()

    speakers, languages = gui_app.collect_filter_options(res)
    assert speakers == ["Speaker 1", "Speaker 2"]
    assert languages == [("en", "English (en)"), ("ar", "Arabic (ar)")]

    metrics = gui_app.build_summary_metrics(res)
    assert metrics["duration_label"] == "00:07"
    assert metrics["runtime_label"] == "1.42 s"
    assert metrics["speakers_label"] == "2 / 2"
    assert metrics["segments_count"] == 2
    assert metrics["languages"] == ["English (en)", "Arabic (ar)"]

    exports = gui_app.build_export_payloads(res, source_name="My Meeting (Final).mp3")
    txt_name, txt_body, txt_mime = exports["txt"]
    json_name, json_body, json_mime = exports["json"]

    assert txt_name == "My_Meeting_Final_transcript.txt"
    assert "text/plain" in txt_mime
    assert "[00:00 - 00:03] Speaker 1 [en]: Welcome to the remote control design meeting." in txt_body
    assert "[00:04 - 00:06] Speaker 2 [ar]: أهلاً بكم في اجتماع المشروع." in txt_body

    assert json_name == "My_Meeting_Final_transcript.json"
    assert "application/json" in json_mime
    parsed = json.loads(json_body)
    assert parsed["status"] == "ok"
    assert len(parsed["transcript"]) == 2
    assert "waveform_preview" not in parsed


# ---------------------------------------------------------------------------
# 3. Fine-tuned checkpoint path & HF Hub ID validation tests
# ---------------------------------------------------------------------------


def test_finetuned_checkpoint_validation(tmp_path: Path) -> None:
    # Blank / whitespace -> invalid
    ok, kind, _ = gui_app.validate_finetuned_checkpoint("")
    assert not ok and kind == "invalid"
    ok, kind, _ = gui_app.validate_finetuned_checkpoint("   ")
    assert not ok and kind == "invalid"

    # Missing local paths -> invalid
    for missing in (
        str(tmp_path / "does_not_exist"),
        "checkpoints/whisper_small_en_ami/best_model",
        "./local_ckpt",
        "single_token_without_slash",
    ):
        ok, kind, msg = gui_app.validate_finetuned_checkpoint(missing)
        assert not ok and kind == "invalid" and msg

    # Existing file (not directory) -> invalid
    some_file = tmp_path / "model.safetensors"
    some_file.write_bytes(b"stub")
    ok, kind, msg = gui_app.validate_finetuned_checkpoint(str(some_file))
    assert not ok and kind == "invalid" and "not a file" in msg

    # Existing empty directory -> invalid
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    ok, kind, msg = gui_app.validate_finetuned_checkpoint(str(empty_dir))
    assert not ok and kind == "invalid" and "config.json" in msg

    # Valid full checkpoint dir & valid LoRA dir -> valid ("local")
    full_dir = tmp_path / "best_model"
    full_dir.mkdir()
    (full_dir / "config.json").write_text("{}", encoding="utf-8")
    ok, kind, _ = gui_app.validate_finetuned_checkpoint(str(full_dir))
    assert ok and kind == "local"

    lora_dir = tmp_path / "lora_model"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    ok, kind, _ = gui_app.validate_finetuned_checkpoint(str(lora_dir))
    assert ok and kind == "local"

    # Valid Hugging Face Hub repo ID -> valid ("hub")
    ok, kind, msg = gui_app.validate_finetuned_checkpoint("omar-hamed-cs/whisper-small-en-ami")
    assert ok and kind == "hub" and "Hugging Face Hub" in msg


# ---------------------------------------------------------------------------
# 4. Pipeline byte execution: ok, no_speech, error, exception & temp cleanup
# ---------------------------------------------------------------------------


def test_execute_pipeline_on_bytes_handles_ok_no_speech_error_and_exceptions() -> None:
    sr = 16000
    pipeline = MeetingAIPipeline(
        config=load_config(),
        asr_backend=_MockASR(mode="multilingual"),
        embedder=_MockEmbedder(),
    )

    # 1. Happy path ("ok")
    meeting_wav = _wav_bytes(
        np.concatenate(
            [
                np.zeros(int(0.5 * sr), dtype=np.float32),
                _make_tone(3.0, 220.0, sr),
                np.zeros(int(1.0 * sr), dtype=np.float32),
                _make_tone(3.0, 440.0, sr),
                np.zeros(int(0.5 * sr), dtype=np.float32),
            ]
        ),
        sr=sr,
    )
    progress_events: list[tuple[str, float]] = []
    res_ok = gui_app.execute_pipeline_on_bytes(
        pipeline=pipeline,
        audio_bytes=meeting_wav,
        filename="team_sync.wav",
        num_speakers=2,
        model_mode="multilingual",
        extract_features=True,
        progress_callback=lambda stage, pct: progress_events.append((stage, pct)),
    )
    assert res_ok.status == "ok"
    assert res_ok.metadata["source"] == "team_sync.wav"
    assert res_ok.features is not None
    assert len(res_ok.transcript) == 2
    assert {e.language for e in res_ok.transcript} == {"en", "ar"}
    assert progress_events[-1] == ("done", 1.0)

    # 2. Silent audio ("no_speech") — features still extracted for visualization
    silent_wav = _wav_bytes(np.zeros(sr * 2, dtype=np.float32), sr=sr)
    res_silent = gui_app.execute_pipeline_on_bytes(
        pipeline=pipeline,
        audio_bytes=silent_wav,
        filename="silence.wav",
        num_speakers=2,
        model_mode="baseline",
        extract_features=True,
    )
    assert res_silent.status == "no_speech"
    assert res_silent.features is not None
    assert res_silent.transcript == []
    assert res_silent.metadata["source"] == "silence.wav"

    # 3. Corrupt audio ("error")
    res_corrupt = gui_app.execute_pipeline_on_bytes(
        pipeline=pipeline,
        audio_bytes=b"RIFF\x00\x00\x00\x00CORRUPT_DATA",
        filename="broken.wav",
        num_speakers=2,
        model_mode="baseline",
    )
    assert res_corrupt.status == "error"
    assert res_corrupt.error_message

    # 4. Empty 0-byte upload ("error")
    res_empty = gui_app.execute_pipeline_on_bytes(
        pipeline=pipeline,
        audio_bytes=b"",
        filename="empty.wav",
        num_speakers=2,
        model_mode="baseline",
    )
    assert res_empty.status == "error"
    assert res_empty.error_message and "empty" in res_empty.error_message.lower()

    # 5. Unexpected runtime failure inside pipeline -> wrapped cleanly as status="error"
    class _CrashingPipeline:
        def run(self, _request):
            raise RuntimeError("Simulated model load failure")

    res_crash = gui_app.execute_pipeline_on_bytes(
        pipeline=_CrashingPipeline(),  # type: ignore[arg-type]
        audio_bytes=meeting_wav,
        filename="crash.wav",
        num_speakers=2,
        model_mode="baseline",
    )
    assert res_crash.status == "error"
    assert "Simulated model load failure" in (res_crash.error_message or "")


# ---------------------------------------------------------------------------
# 5. Headless Streamlit AppTest verification across UI modes & result states
# ---------------------------------------------------------------------------


def test_streamlit_apptest_controls_and_ok_no_speech_error_rendering() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = str(_REPO_ROOT / "app.py")

    # 1. Initial boot: controls present, simultaneous speech note visible, no exceptions
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Simultaneous Speech Limitation" in info.value for info in at.info)

    # Sidebar radio has exact 3 modes; selecting Fine-Tuned with blank checkpoint shows error
    mode_radio = at.sidebar.radio[0]
    assert list(mode_radio.options) == list(gui_app.MODEL_MODE_LABELS.keys())

    mode_radio.set_value("Fine-Tuned (AMI whisper-small.en)").run()
    assert not at.exception
    assert len(at.sidebar.text_input) == 1
    assert len(at.sidebar.error) >= 1

    # Selecting Multilingual shows NO manual language selector in sidebar
    mode_radio.set_value("Multilingual (Auto Language Detection)").run()
    assert not at.exception
    sidebar_select_labels = [sb.label for sb in at.sidebar.selectbox]
    assert not any("language" in lbl.lower() for lbl in sidebar_select_labels)

    # 2. Render `ok` bilingual state: metrics, plots (closed), search/speaker/language filters
    ok_result = _build_sample_bilingual_result()
    at.session_state["meetingai_last_result"] = ok_result
    at.session_state["meetingai_last_source"] = "demo_bilingual.wav"
    at.run()
    assert not at.exception
    assert len(plt.get_fignums()) == 0  # Matplotlib figures closed to prevent leaks

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Audio Duration"] == "00:07"
    assert metric_values["Speakers Found"] == "2 / 2"
    assert metric_values["Transcript Segments"] == "2"
    assert metric_values["Detected Languages"] == "2"

    # Apply real-time keyword search filter -> narrows rendered transcript to 1 match
    search_boxes = [ti for ti in at.text_input if ti.key == "meetingai_search_query"]
    assert len(search_boxes) == 1
    search_boxes[0].set_value("remote").run()
    assert not at.exception
    assert any("Showing **1** of **2**" in cap.value for cap in at.caption)

    # Clear keyword search and exercise Speaker + Detected Language filters
    search_boxes = [ti for ti in at.text_input if ti.key == "meetingai_search_query"]
    search_boxes[0].set_value("").run()
    speaker_selects = [sb for sb in at.selectbox if sb.key == "meetingai_speaker_filter"]
    assert len(speaker_selects) == 1
    speaker_selects[0].set_value("Speaker 2").run()
    assert not at.exception
    assert any("Showing **1** of **2**" in cap.value for cap in at.caption)

    lang_selects = [sb for sb in at.selectbox if sb.key == "meetingai_language_filter"]
    assert len(lang_selects) == 1
    lang_selects[0].set_value("Arabic (ar)").run()
    assert not at.exception
    assert any("Showing **1** of **2**" in cap.value for cap in at.caption)

    # 3. Render `no_speech` state: info banner + acoustic plots rendered without crashing
    silent_feats = extract_audio_features(
        np.zeros(16000 * 2, dtype=np.float32),
        sample_rate=16000,
        vad_threshold_used=0.002,
    )
    no_speech_result = PipelineResult(
        status="no_speech",
        metadata={
            "source": "quiet.wav",
            "duration_sec": 2.0,
            "processing_time_sec": 0.12,
            "num_speakers_requested": 2,
            "num_speakers_found": 0,
        },
        features=silent_feats,
        warnings=["No speech detected in the recording."],
    )
    at.session_state["meetingai_last_result"] = no_speech_result
    at.session_state["meetingai_last_source"] = "quiet.wav"
    at.run()
    assert not at.exception
    assert len(plt.get_fignums()) == 0
    assert any("No speech detected" in info.value for info in at.info)

    # 4. Render `error` state: clean error alert with error_message, no crash
    err_result = PipelineResult(
        status="error",
        error_message="Could not decode audio file 'broken.wav': invalid header.",
        metadata={"source": "broken.wav"},
    )
    at.session_state["meetingai_last_result"] = err_result
    at.session_state["meetingai_last_source"] = "broken.wav"
    at.run()
    assert not at.exception
    assert any("invalid header" in err.value for err in at.error)
