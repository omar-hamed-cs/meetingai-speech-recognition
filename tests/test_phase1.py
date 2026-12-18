"""Phase 1 unit tests: config splits, AMI XML parsing, overlap filtering, and schemas."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import requests

import meetingai.dataset as dataset_mod
from meetingai.config import AMIConfig, AMISplitConfig, DatasetPrepConfig, load_config
from meetingai.dataset import (
    AMISegment,
    _DownloadThrottler,
    _download_file_resumable,
    build_meeting_reference_text,
    download_ami_audio,
    extract_ami_annotations_zip,
    filter_non_overlapping_segments,
    pack_same_speaker_segments,
    parse_meeting_annotations,
    parse_segments_xml,
    prepare_ami_manifests,
)
from meetingai.schemas import (
    AudioFeatures,
    PipelineRequest,
    PipelineResult,
    SpeakerTurn,
    TimeSegment,
    TranscriptEntry,
    VADConfig,
)


# ---------------------------------------------------------------------------
# 1. Fixed 44 / 8 / 8 AMI split tests & zero-leakage guarantees
# ---------------------------------------------------------------------------


def test_default_config_exact_44_8_8_splits_and_zero_leakage() -> None:
    cfg = load_config()
    splits = cfg.ami.splits

    assert len(splits.train_meetings) == 44
    assert len(splits.val_meetings) == 8
    assert len(splits.test_meetings) == 8
    assert len(splits.all_meetings) == 60

    train_set = set(splits.train_meetings)
    val_set = set(splits.val_meetings)
    test_set = set(splits.test_meetings)

    # Zero leakage at both meeting and session level
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    assert set(splits.train_sessions) == {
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
    }
    assert set(splits.val_sessions) == {"ES2003", "ES2011"}
    assert set(splits.test_sessions) == {"ES2004", "ES2014"}

    assert splits.split_for_meeting("ES2002a") == "train"
    assert splits.split_for_meeting("ES2003d") == "val"
    assert splits.split_for_meeting("ES2014b") == "test"


def test_split_config_rejects_session_leakage_and_duplicates() -> None:
    with pytest.raises(ValueError, match="Leakage between train and test"):
        AMISplitConfig(
            train_sessions=("ES2002", "ES2004"),
            val_sessions=("ES2003",),
            test_sessions=("ES2004",),
            enforce_official_counts=False,
        )

    with pytest.raises(ValueError, match="Duplicate entries"):
        AMISplitConfig(
            train_sessions=("ES2002", "ES2002"),
            val_sessions=("ES2003",),
            test_sessions=("ES2004",),
            enforce_official_counts=False,
        )


# ---------------------------------------------------------------------------
# 2. AMI XML parsing fixtures (single-ID, range href, punctuation, non-lexical)
# ---------------------------------------------------------------------------


def _write_mock_ami_meeting(ann_dir: Path, meeting_id: str = "ES2002a") -> None:
    words_dir = ann_dir / "words"
    segments_dir = ann_dir / "segments"
    words_dir.mkdir(parents=True, exist_ok=True)
    segments_dir.mkdir(parents=True, exist_ok=True)

    # Speaker A: tests single-ID ref, range ref crossing non-lexical tags,
    # non-lexicographic ID ordering (words9 -> words10 -> words10a),
    # punctuation attachment, HTML/XML entities, and transcriber fallback times.
    words_a = f"""<?xml version="1.0" encoding="ISO-8859-1" standalone="yes"?>
<nite:root nite:id="{meeting_id}.A.words" xmlns:nite="http://nite.sourceforge.net/">
  <w nite:id="{meeting_id}.A.words0" starttime="1.00" endtime="1.60">Hello</w>
  <w nite:id="{meeting_id}.A.words1" starttime="2.00" endtime="2.40">Okay</w>
  <w nite:id="{meeting_id}.A.words2" punc="true">,</w>
  <vocalsound nite:id="{meeting_id}.A.words3" starttime="2.45" endtime="2.60" type="laugh"/>
  <w nite:id="{meeting_id}.A.words4" starttime="2.60" endtime="2.90">it&#39;s</w>
  <disfmarker nite:id="{meeting_id}.A.words5"/>
  <w nite:id="{meeting_id}.A.words9" starttime="2.90" endtime="3.30">R&amp;D</w>
  <w nite:id="{meeting_id}.A.words10" starttime="3.30" endtime="3.70">don&amp;#39;t</w>
  <w nite:id="{meeting_id}.A.words10a" starttime="3.70" endtime="4.10">stop</w>
  <gap nite:id="{meeting_id}.A.words11"/>
  <w nite:id="{meeting_id}.A.words12" punc="true">!</w>
  <w nite:id="{meeting_id}.A.words13">(great</w>
  <w nite:id="{meeting_id}.A.words14">idea)</w>
  <vocalsound nite:id="{meeting_id}.A.words15" starttime="12.00" endtime="12.80" type="cough"/>
</nite:root>
"""
    segs_a = f"""<?xml version="1.0" encoding="ISO-8859-1" standalone="yes"?>
<nite:root nite:id="{meeting_id}.A.segments" xmlns:nite="http://nite.sourceforge.net/">
  <segment nite:id="{meeting_id}.A.segs.1" transcriber_start="0.95" transcriber_end="1.65">
    <nite:child href="{meeting_id}.A.words.xml#id({meeting_id}.A.words0)"/>
  </segment>
  <segment nite:id="{meeting_id}.A.segs.2" transcriber_start="1.95" transcriber_end="4.20">
    <nite:child href="{meeting_id}.A.words.xml#id({meeting_id}.A.words1)..id({meeting_id}.A.words12)"/>
  </segment>
  <segment nite:id="{meeting_id}.A.segs.3" transcriber_start="8.00" transcriber_end="9.20">
    <nite:child href="{meeting_id}.A.words.xml#id({meeting_id}.A.words13)..id({meeting_id}.A.words14)"/>
  </segment>
  <segment nite:id="{meeting_id}.A.segs.4" transcriber_start="12.00" transcriber_end="12.80">
    <nite:child href="{meeting_id}.A.words.xml#id({meeting_id}.A.words15)"/>
  </segment>
</nite:root>
"""
    # Speaker B: one segment overlapping A.segs.2, one touching A.segs.3 at 9.20,
    # and one overlapping A's cough at 12.00..12.80.
    words_b = f"""<?xml version="1.0" encoding="ISO-8859-1" standalone="yes"?>
<nite:root nite:id="{meeting_id}.B.words" xmlns:nite="http://nite.sourceforge.net/">
  <w nite:id="{meeting_id}.B.words0" starttime="3.50" endtime="4.50">Right</w>
  <w nite:id="{meeting_id}.B.words1" punc="true">.</w>
  <w nite:id="{meeting_id}.B.words2" starttime="9.20" endtime="10.40">Agreed</w>
  <w nite:id="{meeting_id}.B.words3" punc="true">.</w>
  <w nite:id="{meeting_id}.B.words4" starttime="11.50" endtime="13.20">Next</w>
  <w nite:id="{meeting_id}.B.words5" starttime="13.20" endtime="13.90">slide</w>
</nite:root>
"""
    segs_b = f"""<?xml version="1.0" encoding="ISO-8859-1" standalone="yes"?>
<nite:root nite:id="{meeting_id}.B.segments" xmlns:nite="http://nite.sourceforge.net/">
  <segment nite:id="{meeting_id}.B.segs.1" transcriber_start="3.50" transcriber_end="4.50">
    <nite:child href="{meeting_id}.B.words.xml#id({meeting_id}.B.words0)..id({meeting_id}.B.words1)"/>
  </segment>
  <segment nite:id="{meeting_id}.B.segs.2" transcriber_start="9.20" transcriber_end="10.40">
    <nite:child href="{meeting_id}.B.words.xml#id({meeting_id}.B.words2)..id({meeting_id}.B.words3)"/>
  </segment>
  <segment nite:id="{meeting_id}.B.segs.3" transcriber_start="11.50" transcriber_end="13.90">
    <nite:child href="{meeting_id}.B.words.xml#id({meeting_id}.B.words4)..id({meeting_id}.B.words5)"/>
  </segment>
</nite:root>
"""

    (words_dir / f"{meeting_id}.A.words.xml").write_text(words_a, encoding="utf-8")
    (segments_dir / f"{meeting_id}.A.segments.xml").write_text(segs_a, encoding="utf-8")
    (words_dir / f"{meeting_id}.B.words.xml").write_text(words_b, encoding="utf-8")
    (segments_dir / f"{meeting_id}.B.segments.xml").write_text(segs_b, encoding="utf-8")


def test_ami_xml_parsing_single_range_punc_entities_and_non_lexical(tmp_path: Path) -> None:
    _write_mock_ami_meeting(tmp_path, meeting_id="ES2002a")

    segs_a = parse_segments_xml(
        tmp_path / "segments" / "ES2002a.A.segments.xml",
        tmp_path / "words" / "ES2002a.A.words.xml",
        meeting_id="ES2002a",
        speaker="A",
    )
    assert len(segs_a) == 4

    # Single-ID ref
    assert segs_a[0].text == "Hello"
    assert segs_a[0].start_time == pytest.approx(1.0)
    assert segs_a[0].end_time == pytest.approx(1.6)

    # Range ref in document order, entities unescaped, punctuation attached, non-lexical skipped
    assert segs_a[1].text == "Okay, it's R&D don't stop!"
    assert segs_a[1].start_time == pytest.approx(2.0)
    assert segs_a[1].end_time == pytest.approx(4.1)

    # Fallback to transcriber_start / transcriber_end when words lack timestamps
    assert segs_a[2].text == "(great idea)"
    assert segs_a[2].start_time == pytest.approx(8.0)
    assert segs_a[2].end_time == pytest.approx(9.2)

    # Non-lexical-only segment preserved as timed interval with has_lexical_text=False
    assert segs_a[3].text == ""
    assert segs_a[3].has_lexical_text is False
    assert segs_a[3].start_time == pytest.approx(12.0)
    assert segs_a[3].end_time == pytest.approx(12.8)


def test_cross_speaker_overlap_exclusion_and_touching_boundary(tmp_path: Path) -> None:
    _write_mock_ami_meeting(tmp_path, meeting_id="ES2002a")
    all_segs = parse_meeting_annotations(
        meeting_id="ES2002a",
        annotations_dir=tmp_path,
        speakers=("A", "B"),
    )

    kept, stats = filter_non_overlapping_segments(
        all_segs,
        min_duration_sec=0.3,
        max_duration_sec=30.0,
        overlap_tolerance_sec=0.0,
    )

    kept_ids = [s.segment_id for s in kept]
    # A.segs.1 [1.0, 1.6] -> clean, kept
    # A.segs.2 [2.0, 4.1] overlaps B.segs.1 [3.5, 4.5] -> BOTH excluded
    # A.segs.3 [8.0, 9.2] touches B.segs.2 [9.2, 10.4] -> exact touch is NOT overlap -> BOTH kept
    # A.segs.4 [12.0, 12.8] is non-lexical cough -> excluded, AND excludes overlapping B.segs.3 [11.5, 13.9]
    assert kept_ids == [
        "ES2002a.A.segs.1",
        "ES2002a.A.segs.3",
        "ES2002a.B.segs.2",
    ]
    assert stats["excluded_non_lexical"] == 1
    assert stats["excluded_overlap"] == 3
    assert stats["kept"] == 3


def test_duration_filter_and_same_speaker_packing() -> None:
    segments = [
        # Too short (<0.3s)
        AMISegment("ES2002a", "A", "s0", 0.0, 0.2, "Uh"),
        # Two consecutive clean segments from A with 0.3s gap -> should pack
        AMISegment("ES2002a", "A", "s1", 1.0, 2.5, "Welcome everyone."),
        AMISegment("ES2002a", "A", "s2", 2.8, 4.2, "Let's start."),
        # Another speaker B in the gap between A's s3 and s4 -> must NOT pack across B
        AMISegment("ES2002a", "A", "s3", 10.0, 11.0, "First point."),
        AMISegment("ES2002a", "B", "b1", 11.1, 11.3, "", has_lexical_text=False),
        AMISegment("ES2002a", "A", "s4", 11.4, 12.6, "Second point."),
        # Too long (>30.0s)
        AMISegment("ES2002a", "C", "c1", 20.0, 55.0, "Very long monologue."),
    ]

    kept, stats = filter_non_overlapping_segments(
        segments, min_duration_sec=0.3, max_duration_sec=30.0
    )
    assert stats["excluded_duration"] == 2
    assert stats["excluded_non_lexical"] == 1
    assert [s.segment_id for s in kept] == ["s1", "s2", "s3", "s4"]

    packed = pack_same_speaker_segments(
        kept,
        all_meeting_segments=segments,
        max_gap_sec=0.5,
        max_duration_sec=20.0,
    )
    assert len(packed) == 3
    assert packed[0].text == "Welcome everyone. Let's start."
    assert packed[0].start_time == pytest.approx(1.0)
    assert packed[0].end_time == pytest.approx(4.2)
    # s3 and s4 were NOT merged because speaker B had an active interval between them
    assert packed[1].segment_id == "s3"
    assert packed[2].segment_id == "s4"


def test_prepare_manifests_and_zip_extraction(tmp_path: Path) -> None:
    # Test selective ZIP extraction (keeps words/, segments/, corpusResources/ only)
    zip_path = tmp_path / "ami_mock.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ami_public_manual_1.6.2/words/test.txt", "w")
        zf.writestr("ami_public_manual_1.6.2/segments/test.txt", "s")
        zf.writestr("ami_public_manual_1.6.2/corpusResources/meetings.xml", "<m/>")
        zf.writestr("ami_public_manual_1.6.2/automatic/ignored.xml", "<x/>")

    extracted_dir = tmp_path / "extracted_ann"
    counts = extract_ami_annotations_zip(zip_path, extracted_dir)
    assert counts == {"words": 1, "segments": 1, "corpusResources": 1}
    assert not (extracted_dir / "automatic").exists()

    # Test manifest generation with small custom split (train/val/test)
    ann_dir = tmp_path / "annotations"
    _write_mock_ami_meeting(ann_dir, "ES2002a")
    _write_mock_ami_meeting(ann_dir, "ES2003a")
    _write_mock_ami_meeting(ann_dir, "ES2004a")

    small_splits = AMISplitConfig(
        train_sessions=("ES2002",),
        val_sessions=("ES2003",),
        test_sessions=("ES2004",),
        parts=("a",),
        enforce_official_counts=False,
    )
    manifests_dir = tmp_path / "manifests"
    summary = prepare_ami_manifests(
        audio_dir=tmp_path / "audio",
        annotations_dir=ann_dir,
        manifests_dir=manifests_dir,
        splits=small_splits,
        prep_config=DatasetPrepConfig(),
        speakers=("A", "B"),
    )

    train_json = json.loads((manifests_dir / "train.json").read_text(encoding="utf-8"))
    val_json = json.loads((manifests_dir / "val.json").read_text(encoding="utf-8"))
    test_json = json.loads((manifests_dir / "test.json").read_text(encoding="utf-8"))

    assert train_json["usage"] == "training"
    assert val_json["usage"] == "validation"
    assert test_json["usage"] == "evaluation_only"
    assert summary["train"]["kept_final"] == 3
    assert summary["val"]["kept_final"] == 3
    assert summary["test"]["meetings_count"] == 1
    assert (manifests_dir / "train.csv").is_file()
    assert (manifests_dir / "val.csv").is_file()
    assert not (manifests_dir / "test.csv").exists()

    ref_text = build_meeting_reference_text("ES2004a", ann_dir, speakers=("A", "B"))
    assert "Hello" in ref_text and "Agreed." in ref_text
    assert test_json["meetings"][0]["reference_text"] == ref_text


# ---------------------------------------------------------------------------
# 3. Public schemas & PipelineResult search / TXT / JSON export tests
# ---------------------------------------------------------------------------


def test_schema_validation() -> None:
    req = PipelineRequest(audio_source="sample.wav", num_speakers=3, model_mode="multilingual")
    assert req.num_speakers == 3

    with pytest.raises(ValueError, match="num_speakers"):
        PipelineRequest(audio_source="sample.wav", num_speakers=1)
    with pytest.raises(ValueError, match="num_speakers"):
        PipelineRequest(audio_source="sample.wav", num_speakers=5)
    with pytest.raises(ValueError, match="model_mode"):
        PipelineRequest(audio_source="sample.wav", num_speakers=2, model_mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_chunk_sec"):
        VADConfig(max_chunk_sec=35.0)

    seg1 = TimeSegment(1.0, 5.0)
    seg2 = TimeSegment(4.0, 8.0)
    assert seg1.overlaps(seg2)
    assert seg1.overlap_duration(seg2) == pytest.approx(1.0)


def test_pipeline_result_search_and_exports(tmp_path: Path) -> None:
    features = AudioFeatures(
        sample_rate=16000,
        duration_sec=10.0,
        waveform_preview=np.zeros(100, dtype=np.float32),
        waveform_times=np.linspace(0.0, 10.0, 100, dtype=np.float32),
        spectrogram_db=np.zeros((64, 50), dtype=np.float32),
        spectrogram_freqs=np.linspace(0.0, 8000.0, 64, dtype=np.float32),
        spectrogram_times=np.linspace(0.0, 10.0, 50, dtype=np.float32),
        mfcc=np.zeros((13, 50), dtype=np.float32),
        mfcc_times=np.linspace(0.0, 10.0, 50, dtype=np.float32),
        frame_energies=np.zeros(50, dtype=np.float32),
        frame_times=np.linspace(0.0, 10.0, 50, dtype=np.float32),
        vad_threshold_used=0.012,
    )

    result = PipelineResult(
        status="ok",
        metadata={"model_mode": "multilingual", "duration_sec": 10.0},
        features=features,
        vad_segments=[TimeSegment(0.5, 4.0), TimeSegment(5.0, 9.0)],
        speaker_turns=[
            SpeakerTurn("Speaker 1", 0.5, 4.0),
            SpeakerTurn("Speaker 2", 5.0, 9.0),
        ],
        transcript=[
            TranscriptEntry(
                id=1,
                start=0.5,
                end=4.0,
                speaker="Speaker 1",
                text="Welcome to the remote control design meeting.",
                language="en",
                language_name="English",
                language_confidence=0.98,
            ),
            TranscriptEntry(
                id=2,
                start=5.0,
                end=9.0,
                speaker="Speaker 2",
                text="أهلاً بكم في اجتماع المشروع.",
                language="ar",
                language_name="Arabic",
                language_confidence=0.95,
            ),
        ],
        warnings=["Simultaneous speech separation is not performed."],
    )

    # Search filtering
    assert len(result.search("REMOTE")) == 1
    assert len(result.search("REMOTE", case_sensitive=True)) == 0
    assert len(result.search(speaker="Speaker 2")) == 1
    assert len(result.search(language="ar")) == 1
    assert len(result.search(language="Arabic")) == 1
    assert len(result.search(query="اجتماع", speaker="Speaker 2", language="ar")) == 1

    # TXT export (includes language tags automatically for multilingual mode)
    txt_path = tmp_path / "transcript.txt"
    txt_output = result.export_txt(txt_path)
    assert "[00:00 - 00:04] Speaker 1 [en]: Welcome to the remote control design meeting." in txt_output
    assert "[00:05 - 00:09] Speaker 2 [ar]: أهلاً بكم في اجتماع المشروع." in txt_output
    assert txt_path.read_text(encoding="utf-8").strip() == txt_output

    # JSON export (UTF-8 preserved, NumPy arrays excluded)
    json_path = tmp_path / "transcript.json"
    json_output = result.export_json(json_path)
    assert "أهلاً بكم" in json_output
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["status"] == "ok"
    assert parsed["features_summary"]["mfcc_shape"] == [13, 50]
    assert "waveform_preview" not in parsed
    assert len(parsed["transcript"]) == 2


# ---------------------------------------------------------------------------
# 4. Offline AMI downloader resilience (503 Retry-After, resume & recovery)
# ---------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(
        self,
        status_code: int,
        payload: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = dict(headers or {})

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"{self.status_code} Server Error", response=self  # type: ignore[arg-type]
            )

    def iter_content(self, chunk_size: int = 1024):
        for i in range(0, len(self._payload), chunk_size):
            yield self._payload[i : i + chunk_size]


def _make_valid_wav_bytes(payload_len: int = 64) -> bytes:
    return b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE" + (b"\x01" * (40 + payload_len))


def test_download_resumable_retries_503_with_retry_after_and_resumes_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_bytes = _make_valid_wav_bytes(60)  # 112 bytes total
    sleeps: list[float] = []
    seen_ranges: list[str | None] = []
    monkeypatch.setattr(dataset_mod.time, "sleep", lambda s: sleeps.append(float(s)))

    attempts = {"n": 0}

    class _FakeSession:
        def get(self, url: str, headers: dict[str, str], stream: bool, timeout: int):
            attempts["n"] += 1
            seen_ranges.append(headers.get("Range"))
            if attempts["n"] == 1:
                return _FakeHTTPResponse(503, headers={"Retry-After": "7"})
            if attempts["n"] == 2:
                # Truncated mid-stream: Content-Length is full size, only 60 bytes yielded
                return _FakeHTTPResponse(
                    200,
                    payload=full_bytes[:60],
                    headers={"Content-Length": str(len(full_bytes))},
                )
            # Resumed range request yields remaining bytes
            return _FakeHTTPResponse(
                206,
                payload=full_bytes[60:],
                headers={"Content-Length": str(len(full_bytes) - 60)},
            )

        def close(self) -> None:
            return None

    dest = tmp_path / "ES2002b.Mix-Headset.wav"
    throttler = _DownloadThrottler(min_interval_sec=0.0)
    out = _download_file_resumable(
        "https://example.invalid/ES2002b.Mix-Headset.wav",
        dest,
        max_retries=5,
        base_backoff_sec=1.0,
        session=_FakeSession(),  # type: ignore[arg-type]
        throttler=throttler,
    )
    assert out == dest
    assert dest.read_bytes() == full_bytes
    assert attempts["n"] == 3
    assert seen_ranges == [None, None, "bytes=60-"]
    assert sleeps[0] >= 7.0  # Honored Retry-After header

    # Permanent 404 must fail immediately on first attempt (no retry storm)
    attempts_404 = {"n": 0}

    class _Session404:
        def get(self, url: str, headers: dict[str, str], stream: bool, timeout: int):
            attempts_404["n"] += 1
            return _FakeHTTPResponse(404)

        def close(self) -> None:
            return None

    with pytest.raises(RuntimeError, match="HTTP 404"):
        _download_file_resumable(
            "https://example.invalid/missing.wav",
            tmp_path / "missing.wav",
            max_retries=5,
            session=_Session404(),  # type: ignore[arg-type]
        )
    assert attempts_404["n"] == 1


def test_download_ami_audio_sequential_recovery_pass_and_failure_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_bytes = _make_valid_wav_bytes(64)
    monkeypatch.setattr(dataset_mod.time, "sleep", lambda _s: None)

    # ES2002b returns 503 for its entire first pass (2 retries), then succeeds in recovery pass
    call_counts: dict[str, int] = {}

    def _fake_session_get(self, url: str, headers: dict[str, str], stream: bool, timeout: int):
        fname = url.rsplit("/", 1)[-1]
        call_counts[fname] = call_counts.get(fname, 0) + 1
        if fname == "ES2002b.Mix-Headset.wav" and call_counts[fname] <= 2:
            return _FakeHTTPResponse(503)
        return _FakeHTTPResponse(
            200,
            payload=wav_bytes,
            headers={"Content-Length": str(len(wav_bytes))},
        )

    monkeypatch.setattr(requests.Session, "get", _fake_session_get)
    ami_cfg = AMIConfig(
        splits=AMISplitConfig(
            train_sessions=("ES2002",),
            val_sessions=("ES2003",),
            test_sessions=("ES2004",),
            parts=("a",),
            enforce_official_counts=False,
        )
    )

    statuses = download_ami_audio(
        audio_dir=tmp_path / "ok_case",
        ami_config=ami_cfg,
        meetings=["ES2002a", "ES2002b", "ES2002c"],
        max_workers=2,
        max_retries=2,
        request_interval_sec=0.0,
        recovery_cooldown_sec=0.0,
    )
    assert statuses == {
        "ES2002a": "downloaded",
        "ES2002b": "downloaded",
        "ES2002c": "downloaded",
    }
    assert call_counts["ES2002b.Mix-Headset.wav"] == 3

    # Persistent 503 even in recovery pass must raise RuntimeError naming failed meeting(s)
    def _always_503_for_b(self, url: str, headers: dict[str, str], stream: bool, timeout: int):
        if url.endswith("ES2002b.Mix-Headset.wav"):
            return _FakeHTTPResponse(503)
        return _FakeHTTPResponse(
            200,
            payload=wav_bytes,
            headers={"Content-Length": str(len(wav_bytes))},
        )

    monkeypatch.setattr(requests.Session, "get", _always_503_for_b)
    fail_dir = tmp_path / "fail_case"
    with pytest.raises(RuntimeError, match="ES2002b"):
        download_ami_audio(
            audio_dir=fail_dir,
            ami_config=ami_cfg,
            meetings=["ES2002a", "ES2002b"],
            max_workers=2,
            max_retries=2,
            request_interval_sec=0.0,
            recovery_cooldown_sec=0.0,
        )
    # Healthy meeting still succeeded and was persisted for idempotent resume
    assert (fail_dir / "ES2002a.Mix-Headset.wav").is_file()
