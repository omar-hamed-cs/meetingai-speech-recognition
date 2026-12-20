"""Offline unit tests for Whisper fine-tuning, leakage guards, WER, Hungarian eval, and notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import soundfile as sf
import torch

from meetingai.asr import ASRChunkResult
from meetingai.config import AMISplitConfig, load_config
from meetingai.dataset import AMISegment
from meetingai.evaluation import (
    aggregate_diarization_metrics,
    compute_corpus_wer,
    compute_word_errors,
    evaluate_speaker_turns,
    evaluate_test_suite,
    load_vad_config_json,
    normalize_english_text,
    tune_vad_on_validation,
)
from meetingai.finetune import (
    WhisperDataCollator,
    assert_no_test_leakage,
    find_latest_checkpoint,
    load_manifest_clips,
    read_audio_slice_16k,
)
from meetingai.schemas import ModelMode, SpeakerTurn, TimeSegment, VADConfig


# ---------------------------------------------------------------------------
# 1. WhisperDataCollator: masks ONLY padding to -100 while preserving EOS
# ---------------------------------------------------------------------------


class _FakeFeatureExtractor:
    def pad(
        self,
        features: list[dict[str, Any]],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        stacked = np.stack([f["input_features"] for f in features], axis=0)
        return {"input_features": torch.from_numpy(stacked)}


class _FakeWhisperTokenizer:
    """Mimics Whisper tokenizer where pad_token_id == eos_token_id == 50256."""

    pad_token_id = 50256
    eos_token_id = 50256

    def pad(
        self,
        features: list[dict[str, Any]],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        seqs = [list(f["input_ids"]) for f in features]
        max_len = max(len(s) for s in seqs)
        padded_ids = []
        attn_masks = []
        for s in seqs:
            pad_n = max_len - len(s)
            padded_ids.append(s + [self.pad_token_id] * pad_n)
            attn_masks.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        }


class _FakeWhisperProcessor:
    def __init__(self) -> None:
        self.feature_extractor = _FakeFeatureExtractor()
        self.tokenizer = _FakeWhisperTokenizer()


def test_whisper_collator_preserves_eos_and_masks_only_padding() -> None:
    bos_id = 50257
    notimestamps_id = 50362
    eos_id = 50256  # Same ID as pad_token_id in openai/whisper-small.en!

    collator = WhisperDataCollator(
        processor=_FakeWhisperProcessor(),
        decoder_start_token_id=bos_id,
    )

    batch_in = [
        {
            "input_features": np.ones((80, 3000), dtype=np.float32),
            "labels": [bos_id, notimestamps_id, 100, 200, 300, eos_id],
        },
        {
            "input_features": np.zeros((80, 3000), dtype=np.float32),
            "labels": [bos_id, notimestamps_id, 400, eos_id],
        },
    ]

    out = collator(batch_in)
    assert out["input_features"].shape == (2, 80, 3000)

    labels = out["labels"]
    # Leading BOS stripped -> remaining length is 6 - 1 = 5
    assert labels.shape == (2, 5)
    # Row 0: [notimestamps, 100, 200, 300, EOS] — real EOS strictly preserved!
    assert labels[0].tolist() == [notimestamps_id, 100, 200, 300, eos_id]
    # Row 1: [notimestamps, 400, EOS, -100, -100] — real EOS preserved, ONLY padding is -100!
    assert labels[1].tolist() == [notimestamps_id, 400, eos_id, -100, -100]


# ---------------------------------------------------------------------------
# 2. Leakage guard, NVMe slice reader & checkpoint discovery
# ---------------------------------------------------------------------------


def test_leakage_guard_rejects_test_sessions_and_train_val_overlap(tmp_path: Path) -> None:
    splits = AMISplitConfig()

    # Valid disjoint train/val clips pass cleanly
    clean_train = [{"meeting_id": "ES2002a", "text": "hello"}]
    clean_val = [{"meeting_id": "ES2003b", "text": "world"}]
    assert_no_test_leakage(clean_train, clean_val, splits=splits)

    # Held-out test meeting in train -> rejected
    with pytest.raises(ValueError, match="Test data leakage detected in training"):
        assert_no_test_leakage(
            [{"meeting_id": "ES2004a"}], clean_val, splits=splits
        )

    # Held-out test session in val -> rejected
    with pytest.raises(ValueError, match="Test data leakage detected in validation"):
        assert_no_test_leakage(
            clean_train, [{"meeting_id": "ES2014d"}], splits=splits
        )

    # Overlap between train and val -> rejected
    with pytest.raises(ValueError, match="Meeting overlap detected between train and validation"):
        assert_no_test_leakage(
            [{"meeting_id": "ES2002a"}], [{"meeting_id": "ES2002a"}], splits=splits
        )

    # Refuses evaluation_only test manifest file
    test_manifest = tmp_path / "test.json"
    test_manifest.write_text(
        json.dumps({"split": "test", "usage": "evaluation_only", "meetings": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="evaluation-only test manifest"):
        load_manifest_clips(test_manifest)


def test_nvme_audio_slice_reader_and_latest_checkpoint(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr * 5, dtype=np.float32) / float(sr)
    sig = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = tmp_path / "ES2002a.Mix-Headset.wav"
    sf.write(str(wav_path), sig, sr)

    sliced = read_audio_slice_16k(wav_path, start_time=1.0, end_time=3.5, target_sr=16000)
    assert sliced.ndim == 1
    assert sliced.size == pytest.approx(int(2.5 * sr), abs=2)

    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-450").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    assert Path(find_latest_checkpoint(tmp_path) or "").name == "checkpoint-450"


# ---------------------------------------------------------------------------
# 3. Corpus-level word-weighted WER vs. per-meeting WER
# ---------------------------------------------------------------------------


def test_corpus_word_weighted_wer_vs_per_meeting_wer() -> None:
    # Meeting 1: 100 ref words, 10 substitutions -> 10.0% WER
    ref_1 = " ".join(f"word{i}" for i in range(100))
    hyp_1 = " ".join(
        (f"wrong{i}" if i < 10 else f"word{i}") for i in range(100)
    )
    b1 = compute_word_errors(ref_1, hyp_1, normalize=False)
    assert b1.ref_words == 100
    assert b1.edits == 10
    assert b1.wer == pytest.approx(0.10)

    # Meeting 2: 10 ref words, 5 substitutions -> 50.0% WER
    ref_2 = " ".join(f"tok{i}" for i in range(10))
    hyp_2 = " ".join(
        (f"bad{i}" if i < 5 else f"tok{i}") for i in range(10)
    )
    b2 = compute_word_errors(ref_2, hyp_2, normalize=False)
    assert b2.ref_words == 10
    assert b2.edits == 5
    assert b2.wer == pytest.approx(0.50)

    # True corpus WER = (10 + 5) / (100 + 10) = 15 / 110 ≈ 0.136364 (NOT unweighted 0.30!)
    corpus = compute_corpus_wer([b1, b2])
    assert corpus.ref_words == 110
    assert corpus.edits == 15
    assert corpus.wer == pytest.approx(15.0 / 110.0, abs=1e-6)
    assert abs(corpus.wer - 0.30) > 0.15

    # Normalization makes casing/punctuation/British-US spelling consistent
    assert normalize_english_text("Okay, it's the colour!") == normalize_english_text(
        "okay it is the color"
    )


# ---------------------------------------------------------------------------
# 4. Hungarian speaker turn evaluation (arbitrary permutation + overlaps)
# ---------------------------------------------------------------------------


def test_hungarian_speaker_evaluation_permutation_and_overlap() -> None:
    # 4 non-overlapping speakers with completely permuted arbitrary predicted IDs
    ref_segs = [
        AMISegment("ES2004a", "A", "r1", 0.0, 2.0, "hi"),
        AMISegment("ES2004a", "B", "r2", 2.0, 4.0, "hello"),
        AMISegment("ES2004a", "C", "r3", 4.0, 6.0, "okay"),
        AMISegment("ES2004a", "D", "r4", 6.0, 8.0, "thanks"),
    ]
    pred_turns = [
        SpeakerTurn("Speaker 3", 0.0, 2.0),  # maps -> A
        SpeakerTurn("Speaker 1", 2.0, 4.0),  # maps -> B
        SpeakerTurn("Speaker 4", 4.0, 6.0),  # maps -> C
        SpeakerTurn("Speaker 2", 6.0, 8.0),  # maps -> D
    ]

    metrics = evaluate_speaker_turns(
        predicted_turns=pred_turns,
        reference_segments=ref_segs,
        meeting_id="ES2004a",
        frame_step_sec=0.1,
    )
    assert metrics.single_speaker_accuracy == pytest.approx(1.0)
    assert metrics.all_speech_accuracy_any_overlap == pytest.approx(1.0)
    assert metrics.overlap_rate == pytest.approx(0.0)
    assert metrics.missed_speech_rate == pytest.approx(0.0)
    assert metrics.false_alarm_rate == pytest.approx(0.0)
    assert metrics.label_mapping == {
        "Speaker 3": "A",
        "Speaker 1": "B",
        "Speaker 4": "C",
        "Speaker 2": "D",
    }

    # Overlapping reference speech + missed speech + false alarm check
    ref_overlap = [
        AMISegment("ES2004b", "A", "r1", 0.0, 4.0, "talking"),
        AMISegment("ES2004b", "B", "r2", 2.0, 6.0, "overlapping"),
        # [6.0, 8.0] is silence in reference
    ]
    # Predicted Speaker 2 (maps->A) on [0.0, 4.0], Speaker 1 (maps->B) on [4.0, 5.0]
    # Missed [5.0, 6.0] (10 frames), False alarm on [6.0, 7.0] (10 frames)
    pred_overlap = [
        SpeakerTurn("Speaker 2", 0.0, 4.0),
        SpeakerTurn("Speaker 1", 4.0, 5.0),
        SpeakerTurn("Speaker 1", 6.0, 7.0),
    ]
    m_ov = evaluate_speaker_turns(
        predicted_turns=pred_overlap,
        reference_segments=ref_overlap,
        meeting_id="ES2004b",
        frame_step_sec=0.1,
        total_duration_sec=8.0,
    )
    # Ref speech is [0, 6] = 60 frames; overlap [2, 4] = 20 frames -> 33.33%
    assert m_ov.ref_speech_frames == 60
    assert m_ov.overlap_frames == 20
    assert m_ov.overlap_rate == pytest.approx(20.0 / 60.0)
    # Single-speaker ref frames: [0, 2] (20 A) + [4, 6] (20 B) = 40 frames; 30 matched (10 missed)
    assert m_ov.single_speaker_frames == 40
    assert m_ov.single_speaker_accuracy == pytest.approx(30.0 / 40.0)
    assert m_ov.single_speaker_voiced_accuracy == pytest.approx(1.0)
    # Overlap frames [2, 4] have pred=A which is in {A, B} -> 20/20 matched -> all_speech = 50/60
    assert m_ov.all_speech_accuracy_any_overlap == pytest.approx(50.0 / 60.0)
    assert m_ov.missed_speech_rate == pytest.approx(10.0 / 60.0)
    assert m_ov.false_alarm_frames == 10

    agg = aggregate_diarization_metrics([metrics, m_ov])
    assert agg.meeting_id == "CORPUS"
    assert agg.ref_speech_frames == metrics.ref_speech_frames + m_ov.ref_speech_frames


# ---------------------------------------------------------------------------
# 5. End-to-end mocked evaluate_test_suite (caching + submission artifacts)
# ---------------------------------------------------------------------------


class _MockEvalASR:
    def __init__(self, model_mode: ModelMode, text_to_emit: str) -> None:
        self.model_mode: ModelMode = model_mode
        self.model_id = f"mock/{model_mode}"
        self.text_to_emit = text_to_emit
        self.calls = 0

    def transcribe_segments(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: Sequence[TimeSegment],
    ) -> list[ASRChunkResult]:
        self.calls += 1
        if not segments:
            return []
        return [
            ASRChunkResult(
                start=segments[0].start,
                end=segments[-1].end,
                text=self.text_to_emit,
            )
        ]


class _MockEvalEmbedder:
    def embed_batch(
        self, waveforms: Sequence[np.ndarray], sample_rate: int = 16000
    ) -> np.ndarray:
        embs = []
        for idx, _ in enumerate(waveforms):
            vec = np.zeros(8, dtype=np.float32)
            vec[idx % 4] = 1.0
            embs.append(vec)
        return np.vstack(embs)


def test_evaluate_test_suite_caching_and_artifacts(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    ann_dir = tmp_path / "annotations"
    results_dir = tmp_path / "results"
    audio_dir.mkdir()
    (ann_dir / "words").mkdir(parents=True)
    (ann_dir / "segments").mkdir(parents=True)

    sr = 16000
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    wav = (0.5 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    sf.write(str(audio_dir / "ES2004a.Mix-Headset.wav"), wav, sr)

    words_xml = """<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root nite:id="ES2004a.A.words" xmlns:nite="http://nite.sourceforge.net/">
  <w nite:id="ES2004a.A.words0" starttime="0.2" endtime="1.0">Welcome</w>
  <w nite:id="ES2004a.A.words1" starttime="1.0" endtime="2.0">to</w>
  <w nite:id="ES2004a.A.words2" starttime="2.0" endtime="3.0">the</w>
  <w nite:id="ES2004a.A.words3" starttime="3.0" endtime="3.8">meeting</w>
</nite:root>
"""
    segs_xml = """<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root nite:id="ES2004a.A.segments" xmlns:nite="http://nite.sourceforge.net/">
  <segment nite:id="ES2004a.A.segs.1" transcriber_start="0.2" transcriber_end="3.8">
    <nite:child href="ES2004a.A.words.xml#id(ES2004a.A.words0)..id(ES2004a.A.words3)"/>
  </segment>
</nite:root>
"""
    (ann_dir / "words" / "ES2004a.A.words.xml").write_text(words_xml, encoding="utf-8")
    (ann_dir / "segments" / "ES2004a.A.segments.xml").write_text(segs_xml, encoding="utf-8")

    base_asr = _MockEvalASR("baseline", "welcome to a meeting")  # 1/4 = 25% WER
    ft_asr = _MockEvalASR("finetuned", "welcome to the meeting")  # 0/4 = 0% WER
    cfg = load_config()

    summary = evaluate_test_suite(
        audio_dir=audio_dir,
        annotations_dir=ann_dir,
        results_dir=results_dir,
        config=cfg,
        meetings=["ES2004a"],
        baseline_asr=base_asr,
        finetuned_asr=ft_asr,
        embedder=_MockEvalEmbedder(),
    )

    assert summary["asr"]["baseline_corpus"]["wer_pct"] == pytest.approx(25.0)
    assert summary["asr"]["finetuned_corpus"]["wer_pct"] == pytest.approx(0.0)
    assert summary["asr"]["improvement"]["absolute_wer_reduction_pp"] == pytest.approx(25.0)
    assert (results_dir / "split_ids.json").is_file()
    assert (results_dir / "evaluation_summary.json").is_file()
    assert (results_dir / "evaluation_report.md").is_file()
    assert (results_dir / "example_transcripts" / "ES2004a_finetuned.txt").is_file()
    assert (results_dir / "example_transcripts" / "ES2004a_finetuned.json").is_file()

    # Re-running without force_rerun must reuse cached predictions cleanly
    assert base_asr.calls == 1 and ft_asr.calls == 1
    evaluate_test_suite(
        audio_dir=audio_dir,
        annotations_dir=ann_dir,
        results_dir=results_dir,
        config=cfg,
        meetings=["ES2004a"],
        baseline_asr=base_asr,
        finetuned_asr=ft_asr,
        embedder=_MockEvalEmbedder(),
    )
    assert base_asr.calls == 1 and ft_asr.calls == 1


# ---------------------------------------------------------------------------
# 6. Validation-only VAD tuning (zero test leakage & JSON config loading)
# ---------------------------------------------------------------------------


def test_validation_vad_tuning_and_config_loading(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    ann_dir = tmp_path / "annotations"
    audio_dir.mkdir()
    (ann_dir / "words").mkdir(parents=True)
    (ann_dir / "segments").mkdir(parents=True)

    sr = 16000
    # 6s synthetic validation recording:
    # - brief loud spike at [0.05, 0.08] (amplitude 1.0) so peak normalization crushes speech
    # - quiet speaker utterance at [1.0, 4.0] (amplitude 0.004 -> RMS ~0.0028 < default 0.005 floor)
    # - silence on [4.0, 6.0]
    sig = np.zeros(sr * 6, dtype=np.float32)
    sig[int(0.05 * sr) : int(0.08 * sr)] = 1.0
    t_speech = np.arange(sr * 3, dtype=np.float32) / float(sr)
    sig[int(1.0 * sr) : int(4.0 * sr)] = (
        0.004 * np.sin(2.0 * np.pi * 260.0 * t_speech)
    ).astype(np.float32)
    sf.write(str(audio_dir / "ES2003a.Mix-Headset.wav"), sig, sr)

    words_xml = """<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root nite:id="ES2003a.A.words" xmlns:nite="http://nite.sourceforge.net/">
  <w nite:id="ES2003a.A.words0" starttime="1.0" endtime="2.5">quiet</w>
  <w nite:id="ES2003a.A.words1" starttime="2.5" endtime="4.0">speech</w>
</nite:root>
"""
    segs_xml = """<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root nite:id="ES2003a.A.segments" xmlns:nite="http://nite.sourceforge.net/">
  <segment nite:id="ES2003a.A.segs.1" transcriber_start="1.0" transcriber_end="4.0">
    <nite:child href="ES2003a.A.words.xml#id(ES2003a.A.words0)..id(ES2003a.A.words1)"/>
  </segment>
</nite:root>
"""
    (ann_dir / "words" / "ES2003a.A.words.xml").write_text(words_xml, encoding="utf-8")
    (ann_dir / "segments" / "ES2003a.A.segments.xml").write_text(segs_xml, encoding="utf-8")

    cfg = load_config()
    # Start from the conservative pre-tuning defaults so the sweep demonstrates recovery
    cfg.vad = VADConfig(
        adaptive_percentile=15.0,
        adaptive_multiplier=2.5,
        adaptive_min_floor=0.005,
        hangover_sec=0.15,
        min_speech_sec=0.25,
    )

    # Must strictly refuse held-out test meetings
    with pytest.raises(ValueError, match="Refusing to tune VAD on held-out test"):
        tune_vad_on_validation(
            audio_dir=audio_dir,
            annotations_dir=ann_dir,
            config=cfg,
            meetings=["ES2004a"],
        )

    out_json = tmp_path / "best_vad_config.json"
    result = tune_vad_on_validation(
        audio_dir=audio_dir,
        annotations_dir=ann_dir,
        output_path=out_json,
        config=cfg,
        meetings=["ES2003a"],
        percentiles=(5.0, 10.0),
        multipliers=(1.4, 1.8),
        min_floors=(0.001, 0.002),
        hangovers=(0.20,),
        min_speech_secs=(0.15,),
    )
    assert out_json.is_file()
    assert result["baseline_metrics"]["missed_speech_rate_pct"] > 50.0
    assert result["best_metrics"]["missed_speech_rate_pct"] < 10.0
    assert result["best_metrics"]["speech_f1_pct"] > result["baseline_metrics"]["speech_f1_pct"]
    assert "BASE" in result["comparison_table"]

    loaded_vad = load_vad_config_json(out_json)
    assert loaded_vad.adaptive_min_floor <= 0.002
    assert loaded_vad.max_chunk_sec == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# 7. MeetingAI Pipeline Notebook nbformat JSON validity & syntax check
# ---------------------------------------------------------------------------


def test_meetingai_pipeline_notebook_is_valid_nbformat_json() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "meetingai_pipeline.ipynb"
    assert nb_path.is_file()

    raw_text = nb_path.read_text(encoding="utf-8")
    assert "A100" not in raw_text

    nb = json.loads(raw_text)
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 9

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 9

    all_code = "\n".join("".join(c["source"]) for c in code_cells)
    for expected_token in (
        "nvidia-smi",
        "MeetingAI_Workspace",
        "/content/local_data/audio",
        "importlib.invalidate_caches()",
        "scripts/prepare_ami.py",
        "scripts/train_whisper.py",
        "scripts/tune_vad.py",
        "scripts/evaluate_test.py",
        "--vad-config",
        'model_mode="multilingual"',
    ):
        assert expected_token in all_code

    # Verify non-magic Python statements in each code cell parse cleanly
    for cell in code_cells:
        py_lines = []
        skip_continuation = False
        for line in cell["source"]:
            stripped = line.lstrip()
            if skip_continuation:
                skip_continuation = stripped.rstrip().endswith("\\")
                continue
            if stripped.startswith(("!", "%")):
                skip_continuation = stripped.rstrip().endswith("\\")
                indent = line[: len(line) - len(stripped)]
                py_lines.append(f"{indent}pass\n")
                continue
            py_lines.append(line)
        ast.parse("".join(py_lines))
