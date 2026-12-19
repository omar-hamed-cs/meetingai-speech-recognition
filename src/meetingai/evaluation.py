"""Fair held-out Test ASR (WER + runtime) and Hungarian speaker diarization evaluation.

Implements Sections 5, 6, and 7:
- Identical VAD segmentation, Whisper decoding settings, and EnglishTextNormalizer for
  baseline (`openai/whisper-small.en`) vs. fine-tuned (`best_model/`).
- Never uses test XML annotations as model input; references are used strictly for scoring.
- Reports per-meeting WER, overall corpus-level word-weighted WER (`total_edits / total_ref_words`),
  absolute/relative WER reduction, and total/per-meeting processing time.
- Evaluates speaker turns on a 100 ms grid with Hungarian optimal label matching
  (`scipy.optimize.linear_sum_assignment`), reporting single-speaker accuracy, all-speech
  accuracy (including overlaps), overlap %, missed-speech rate, and false-alarm rate.
- Writes Section 7 submission artifacts (`split_ids.json`, `evaluation_summary.json`,
  `evaluation_report.md`, and `example_transcripts/`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import inspect
import itertools
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from meetingai.alignment import align_transcript_to_speakers
from meetingai.asr import ASRBackend, ASRChunkResult, WhisperASR
from meetingai.audio import load_audio
from meetingai.config import MeetingAIConfig
from meetingai.dataset import (
    AMISegment,
    build_meeting_reference_text,
    parse_meeting_annotations,
)
from meetingai.diarization import SpeakerDiarizer, SpeakerEmbedder
from meetingai.schemas import PipelineResult, SpeakerTurn, TimeSegment, VADConfig
from meetingai.vad import (
    compute_frame_rms,
    detect_speech_segments,
    detect_speech_segments_from_energies,
)

logger = logging.getLogger(__name__)

OVERLAP_HANDLING_NOTE = (
    "AMI Mix-Headset recordings are single-channel mixtures and K-Means assigns one "
    "hard speaker label per speech window (source separation is out of scope). During "
    "diarization evaluation on a 100 ms grid, optimal 1-to-1 speaker label matching "
    "(Hungarian algorithm) is solved on single-speaker reference frames. We report: "
    "(1) primary label-matched accuracy over single-speaker (non-overlapping) reference "
    "speech, (2) secondary accuracy over all reference speech where overlapping frames "
    "count as matched if the predicted speaker matches any active reference speaker, and "
    "(3) exact reference overlap %, missed-speech rate, and false-alarm rate."
)

_ENGLISH_NORMALIZER: Callable[[str], str] | None = None
_FALLBACK_PUNCT_RE = re.compile(r"[^\w\s']")

# Standard British -> American spelling equivalences (subset of Whisper's english.json
# covering AMI Edinburgh meeting transcripts and general English evaluation).
_UK_TO_US_SPELLING_MAP: dict[str, str] = {
    "acknowledgement": "acknowledgment",
    "acknowledgements": "acknowledgments",
    "aeroplane": "airplane",
    "aeroplanes": "airplanes",
    "aluminium": "aluminum",
    "analogue": "analog",
    "analogues": "analogs",
    "analyse": "analyze",
    "analysed": "analyzed",
    "analyses": "analyzes",
    "analysing": "analyzing",
    "apologise": "apologize",
    "apologised": "apologized",
    "apologising": "apologizing",
    "armour": "armor",
    "artefact": "artifact",
    "artefacts": "artifacts",
    "behaviour": "behavior",
    "behavioural": "behavioral",
    "behaviours": "behaviors",
    "calibre": "caliber",
    "cancelled": "canceled",
    "cancelling": "canceling",
    "catalogue": "catalog",
    "catalogued": "cataloged",
    "catalogues": "catalogs",
    "cataloguing": "cataloging",
    "categorise": "categorize",
    "categorised": "categorized",
    "categorising": "categorizing",
    "centimetre": "centimeter",
    "centimetres": "centimeters",
    "centre": "center",
    "centred": "centered",
    "centres": "centers",
    "centring": "centering",
    "channelled": "channeled",
    "channelling": "channeling",
    "characterise": "characterize",
    "characterised": "characterized",
    "characterising": "characterizing",
    "cheque": "check",
    "cheques": "checks",
    "colour": "color",
    "coloured": "colored",
    "colourful": "colorful",
    "colouring": "coloring",
    "colours": "colors",
    "cosy": "cozy",
    "counsellor": "counselor",
    "counsellors": "counselors",
    "criticise": "criticize",
    "criticised": "criticized",
    "criticising": "criticizing",
    "customise": "customize",
    "customised": "customized",
    "customising": "customizing",
    "defence": "defense",
    "defences": "defenses",
    "dialled": "dialed",
    "dialling": "dialing",
    "dialogue": "dialog",
    "dialogues": "dialogs",
    "emphasise": "emphasize",
    "emphasised": "emphasized",
    "emphasising": "emphasizing",
    "enrol": "enroll",
    "enrolment": "enrollment",
    "favour": "favor",
    "favourable": "favorable",
    "favoured": "favored",
    "favouring": "favoring",
    "favourite": "favorite",
    "favourites": "favorites",
    "favours": "favors",
    "fibre": "fiber",
    "fibres": "fibers",
    "finalise": "finalize",
    "finalised": "finalized",
    "finalising": "finalizing",
    "flavour": "flavor",
    "flavoured": "flavored",
    "flavours": "flavors",
    "fuelled": "fueled",
    "fuelling": "fueling",
    "fulfil": "fulfill",
    "fulfilment": "fulfillment",
    "grey": "gray",
    "harbour": "harbor",
    "honour": "honor",
    "honourable": "honorable",
    "honoured": "honored",
    "humour": "humor",
    "jewellery": "jewelry",
    "judgement": "judgment",
    "judgements": "judgments",
    "kilometre": "kilometer",
    "kilometres": "kilometers",
    "labelled": "labeled",
    "labelling": "labeling",
    "labour": "labor",
    "levelled": "leveled",
    "levelling": "leveling",
    "licence": "license",
    "licences": "licenses",
    "litre": "liter",
    "litres": "liters",
    "manoeuvre": "maneuver",
    "manoeuvres": "maneuvers",
    "marvellous": "marvelous",
    "maximise": "maximize",
    "maximised": "maximized",
    "maximising": "maximizing",
    "memorise": "memorize",
    "memorised": "memorized",
    "metre": "meter",
    "metres": "meters",
    "millimetre": "millimeter",
    "millimetres": "millimeters",
    "minimise": "minimize",
    "minimised": "minimized",
    "minimising": "minimizing",
    "modelled": "modeled",
    "modelling": "modeling",
    "mould": "mold",
    "moulded": "molded",
    "moulding": "molding",
    "neighbour": "neighbor",
    "neighbourhood": "neighborhood",
    "neighbours": "neighbors",
    "odour": "odor",
    "offence": "offense",
    "offences": "offenses",
    "optimise": "optimize",
    "optimised": "optimized",
    "optimising": "optimizing",
    "organisation": "organization",
    "organisational": "organizational",
    "organisations": "organizations",
    "organise": "organize",
    "organised": "organized",
    "organising": "organizing",
    "panelling": "paneling",
    "practise": "practice",
    "practised": "practiced",
    "practising": "practicing",
    "pretence": "pretense",
    "prioritise": "prioritize",
    "prioritised": "prioritized",
    "prioritising": "prioritizing",
    "programme": "program",
    "programmes": "programs",
    "pyjamas": "pajamas",
    "realise": "realize",
    "realised": "realized",
    "realising": "realizing",
    "recognise": "recognize",
    "recognised": "recognized",
    "recognising": "recognizing",
    "rumour": "rumor",
    "rumours": "rumors",
    "sceptical": "skeptical",
    "signalled": "signaled",
    "signalling": "signaling",
    "skilful": "skillful",
    "specialise": "specialize",
    "specialised": "specialized",
    "specialising": "specializing",
    "standardise": "standardize",
    "standardised": "standardized",
    "standardising": "standardizing",
    "storey": "story",
    "storeys": "stories",
    "summarise": "summarize",
    "summarised": "summarized",
    "summarising": "summarizing",
    "theatre": "theater",
    "theatres": "theaters",
    "totalled": "totaled",
    "totalling": "totaling",
    "travelled": "traveled",
    "travelling": "traveling",
    "tyre": "tire",
    "tyres": "tires",
    "utilise": "utilize",
    "utilised": "utilized",
    "utilising": "utilizing",
    "vapour": "vapor",
    "vigour": "vigor",
    "visualise": "visualize",
    "visualised": "visualized",
    "visualising": "visualizing",
    "wilful": "willful",
    "yoghurt": "yogurt",
}


def get_english_normalizer() -> Callable[[str], str]:
    """Return Whisper's `EnglishTextNormalizer` (cached), with deterministic fallback."""
    global _ENGLISH_NORMALIZER
    if _ENGLISH_NORMALIZER is not None:
        return _ENGLISH_NORMALIZER

    try:
        from transformers.models.whisper.english_normalizer import (
            EnglishTextNormalizer,
        )

        params = [
            p
            for name, p in inspect.signature(
                EnglishTextNormalizer.__init__
            ).parameters.items()
            if name != "self"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        if params:
            _ENGLISH_NORMALIZER = EnglishTextNormalizer(dict(_UK_TO_US_SPELLING_MAP))
        else:
            _ENGLISH_NORMALIZER = EnglishTextNormalizer()
    except Exception:  # noqa: BLE001
        logger.warning(
            "transformers EnglishTextNormalizer unavailable; using basic lowercase/punct fallback."
        )

        def _fallback(text: str) -> str:
            cleaned = _FALLBACK_PUNCT_RE.sub(" ", text.lower())
            return re.sub(r"\s+", " ", cleaned).strip()

        _ENGLISH_NORMALIZER = _fallback

    return _ENGLISH_NORMALIZER


def normalize_english_text(text: str) -> str:
    """Apply Whisper EnglishTextNormalizer identically to references and hypotheses."""
    if not text:
        return ""
    normalizer = get_english_normalizer()
    return re.sub(r"\s+", " ", str(normalizer(text))).strip()


# ---------------------------------------------------------------------------
# Exact Word Edit Distance & Corpus-Level Word-Weighted WER
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WERBreakdown:
    """Exact edit-distance counts and WER ratio (`edits / ref_words`)."""

    wer: float
    edits: int
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    hyp_words: int

    @property
    def wer_pct(self) -> float:
        return self.wer * 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wer": round(float(self.wer), 6),
            "wer_pct": round(float(self.wer_pct), 4),
            "edits": int(self.edits),
            "substitutions": int(self.substitutions),
            "deletions": int(self.deletions),
            "insertions": int(self.insertions),
            "hits": int(self.hits),
            "ref_words": int(self.ref_words),
            "hyp_words": int(self.hyp_words),
        }


def _dp_word_edit_counts(
    ref_tokens: Sequence[str],
    hyp_tokens: Sequence[str],
) -> tuple[int, int, int, int]:
    """Exact Levenshtein alignment returning `(substitutions, deletions, insertions, hits)`."""
    n = len(ref_tokens)
    m = len(hyp_tokens)
    if n == 0:
        return 0, 0, m, 0
    if m == 0:
        return 0, n, 0, 0

    # dp[i][j] = minimum edit distance for ref[:i] vs hyp[:j]
    # ops: 0=hit, 1=sub, 2=del, 3=ins
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[:, 0] = np.arange(n + 1, dtype=np.int32)
    dp[0, :] = np.arange(m + 1, dtype=np.int32)
    bt[1:, 0] = 2
    bt[0, 1:] = 3

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp_tokens[j - 1]:
                diag_cost = int(dp[i - 1, j - 1])
                diag_op = 0
            else:
                diag_cost = int(dp[i - 1, j - 1]) + 1
                diag_op = 1
            del_cost = int(dp[i - 1, j]) + 1
            ins_cost = int(dp[i, j - 1]) + 1

            best = diag_cost
            op = diag_op
            if del_cost < best:
                best = del_cost
                op = 2
            if ins_cost < best:
                best = ins_cost
                op = 3

            dp[i, j] = best
            bt[i, j] = op

    subs = dels = ins = hits = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = int(bt[i, j])
        if op == 0:
            hits += 1
            i -= 1
            j -= 1
        elif op == 1:
            subs += 1
            i -= 1
            j -= 1
        elif op == 2:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    return subs, dels, ins, hits


def compute_word_errors(
    reference: str,
    hypothesis: str,
    normalize: bool = True,
) -> WERBreakdown:
    """Compute exact word edit distance and WER using `jiwer` (or exact DP fallback)."""
    ref_text = normalize_english_text(reference) if normalize else reference.strip()
    hyp_text = normalize_english_text(hypothesis) if normalize else hypothesis.strip()

    ref_tokens = ref_text.split()
    hyp_tokens = hyp_text.split()
    n_ref = len(ref_tokens)
    n_hyp = len(hyp_tokens)

    if n_ref == 0:
        return WERBreakdown(
            wer=0.0 if n_hyp == 0 else 1.0,
            edits=n_hyp,
            substitutions=0,
            deletions=0,
            insertions=n_hyp,
            hits=0,
            ref_words=0,
            hyp_words=n_hyp,
        )

    if n_hyp == 0:
        return WERBreakdown(
            wer=1.0,
            edits=n_ref,
            substitutions=0,
            deletions=n_ref,
            insertions=0,
            hits=0,
            ref_words=n_ref,
            hyp_words=0,
        )

    try:
        import jiwer

        out = jiwer.process_words(ref_text, hyp_text)
        subs = int(out.substitutions)
        dels = int(out.deletions)
        ins = int(out.insertions)
        hits = int(out.hits)
    except ImportError:
        subs, dels, ins, hits = _dp_word_edit_counts(ref_tokens, hyp_tokens)

    edits = subs + dels + ins
    return WERBreakdown(
        wer=float(edits) / float(n_ref),
        edits=edits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        hits=hits,
        ref_words=n_ref,
        hyp_words=n_hyp,
    )


def compute_corpus_wer(breakdowns: Sequence[WERBreakdown]) -> WERBreakdown:
    """Compute true corpus-level word-weighted WER (`total_edits / total_ref_words`)."""
    total_subs = sum(b.substitutions for b in breakdowns)
    total_dels = sum(b.deletions for b in breakdowns)
    total_ins = sum(b.insertions for b in breakdowns)
    total_hits = sum(b.hits for b in breakdowns)
    total_ref = sum(b.ref_words for b in breakdowns)
    total_hyp = sum(b.hyp_words for b in breakdowns)
    total_edits = total_subs + total_dels + total_ins

    wer = float(total_edits) / float(total_ref) if total_ref > 0 else 0.0
    return WERBreakdown(
        wer=wer,
        edits=total_edits,
        substitutions=total_subs,
        deletions=total_dels,
        insertions=total_ins,
        hits=total_hits,
        ref_words=total_ref,
        hyp_words=total_hyp,
    )


# ---------------------------------------------------------------------------
# Hungarian-Matched Speaker Turn Evaluation (100 ms Grid)
# ---------------------------------------------------------------------------


@dataclass
class DiarizationEvalMetrics:
    """Per-meeting or corpus-aggregated Hungarian speaker turn evaluation metrics."""

    meeting_id: str
    frame_step_sec: float
    total_frames: int
    ref_speech_frames: int
    single_speaker_frames: int
    overlap_frames: int
    overlap_rate: float
    single_speaker_correct_frames: int
    single_speaker_voiced_frames: int
    single_speaker_accuracy: float
    single_speaker_voiced_accuracy: float
    all_speech_correct_frames: int
    all_speech_accuracy_any_overlap: float
    missed_speech_frames: int
    missed_speech_rate: float
    false_alarm_frames: int
    false_alarm_rate: float
    false_alarm_over_ref_speech: float
    speaker_confusion_frames: int
    speaker_confusion_rate: float
    label_mapping: dict[str, str]
    diarization_runtime_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "meeting_id": self.meeting_id,
            "frame_step_sec": self.frame_step_sec,
            "total_frames": self.total_frames,
            "ref_speech_frames": self.ref_speech_frames,
            "single_speaker_frames": self.single_speaker_frames,
            "overlap_frames": self.overlap_frames,
            "overlap_rate_pct": round(self.overlap_rate * 100.0, 2),
            "single_speaker_correct_frames": self.single_speaker_correct_frames,
            "single_speaker_voiced_frames": self.single_speaker_voiced_frames,
            "single_speaker_accuracy_pct": round(self.single_speaker_accuracy * 100.0, 2),
            "single_speaker_voiced_accuracy_pct": round(
                self.single_speaker_voiced_accuracy * 100.0, 2
            ),
            "all_speech_correct_frames": self.all_speech_correct_frames,
            "all_speech_accuracy_any_overlap_pct": round(
                self.all_speech_accuracy_any_overlap * 100.0, 2
            ),
            "missed_speech_frames": self.missed_speech_frames,
            "missed_speech_rate_pct": round(self.missed_speech_rate * 100.0, 2),
            "false_alarm_frames": self.false_alarm_frames,
            "false_alarm_rate_pct": round(self.false_alarm_rate * 100.0, 2),
            "false_alarm_over_ref_speech_pct": round(
                self.false_alarm_over_ref_speech * 100.0, 2
            ),
            "speaker_confusion_frames": self.speaker_confusion_frames,
            "speaker_confusion_rate_pct": round(self.speaker_confusion_rate * 100.0, 2),
            "label_mapping": dict(self.label_mapping),
            "diarization_runtime_sec": round(float(self.diarization_runtime_sec), 4),
        }


def evaluate_speaker_turns(
    predicted_turns: Sequence[SpeakerTurn],
    reference_segments: Sequence[AMISegment | SpeakerTurn],
    meeting_id: str = "meeting",
    frame_step_sec: float = 0.1,
    total_duration_sec: float | None = None,
    diarization_runtime_sec: float = 0.0,
) -> DiarizationEvalMetrics:
    """Evaluate predicted speaker turns vs. reference segments via Hungarian matching."""
    ref_intervals: list[tuple[str, float, float]] = []
    for seg in reference_segments:
        if isinstance(seg, AMISegment):
            s_t, e_t, spk = float(seg.start_time), float(seg.end_time), str(seg.speaker)
        else:
            s_t, e_t, spk = float(seg.start), float(seg.end), str(seg.speaker)
        if e_t > s_t and s_t >= 0.0:
            ref_intervals.append((spk, s_t, e_t))

    pred_intervals: list[tuple[str, float, float]] = [
        (str(t.speaker), float(t.start), float(t.end))
        for t in predicted_turns
        if t.end > t.start and t.start >= 0.0
    ]

    max_ref_end = max((e for _, _, e in ref_intervals), default=0.0)
    max_pred_end = max((e for _, _, e in pred_intervals), default=0.0)
    horizon = max(max_ref_end, max_pred_end, float(total_duration_sec or 0.0))

    if horizon <= 0.0:
        return DiarizationEvalMetrics(
            meeting_id=meeting_id,
            frame_step_sec=frame_step_sec,
            total_frames=0,
            ref_speech_frames=0,
            single_speaker_frames=0,
            overlap_frames=0,
            overlap_rate=0.0,
            single_speaker_correct_frames=0,
            single_speaker_voiced_frames=0,
            single_speaker_accuracy=0.0,
            single_speaker_voiced_accuracy=0.0,
            all_speech_correct_frames=0,
            all_speech_accuracy_any_overlap=0.0,
            missed_speech_frames=0,
            missed_speech_rate=0.0,
            false_alarm_frames=0,
            false_alarm_rate=0.0,
            false_alarm_over_ref_speech=0.0,
            speaker_confusion_frames=0,
            speaker_confusion_rate=0.0,
            label_mapping={},
            diarization_runtime_sec=diarization_runtime_sec,
        )

    n_frames = max(1, int(math.ceil(horizon / frame_step_sec)))
    ref_active: list[set[str]] = [set() for _ in range(n_frames)]
    pred_labels: list[str | None] = [None] * n_frames

    for spk, s_t, e_t in ref_intervals:
        i0 = max(0, int(math.floor(s_t / frame_step_sec)))
        i1 = min(n_frames, int(math.ceil(e_t / frame_step_sec)))
        for idx in range(i0, i1):
            center = (idx + 0.5) * frame_step_sec
            if s_t <= center < e_t:
                ref_active[idx].add(spk)

    for spk, s_t, e_t in pred_intervals:
        i0 = max(0, int(math.floor(s_t / frame_step_sec)))
        i1 = min(n_frames, int(math.ceil(e_t / frame_step_sec)))
        for idx in range(i0, i1):
            center = (idx + 0.5) * frame_step_sec
            if s_t <= center < e_t and pred_labels[idx] is None:
                pred_labels[idx] = spk

    pred_speakers = sorted({p for p in pred_labels if p is not None})
    ref_speakers = sorted({r for active in ref_active for r in active})
    pred_idx_map = {p: i for i, p in enumerate(pred_speakers)}
    ref_idx_map = {r: j for j, r in enumerate(ref_speakers)}

    # Build confusion matrix on single-speaker reference frames for Hungarian bijection
    confusion = np.zeros((len(pred_speakers), len(ref_speakers)), dtype=np.int64)
    has_single_pair = False
    for active, pred in zip(ref_active, pred_labels):
        if pred is not None and len(active) == 1:
            ref_spk = next(iter(active))
            confusion[pred_idx_map[pred], ref_idx_map[ref_spk]] += 1
            has_single_pair = True

    if not has_single_pair and pred_speakers and ref_speakers:
        for active, pred in zip(ref_active, pred_labels):
            if pred is not None and active:
                for ref_spk in active:
                    confusion[pred_idx_map[pred], ref_idx_map[ref_spk]] += 1

    label_mapping: dict[str, str] = {}
    if confusion.size > 0:
        row_ind, col_ind = linear_sum_assignment(-confusion)
        for r_i, c_i in zip(row_ind, col_ind):
            if confusion[r_i, c_i] > 0:
                label_mapping[pred_speakers[int(r_i)]] = ref_speakers[int(c_i)]

    # Tally frame-level metrics
    ref_speech = 0
    single_frames = 0
    overlap_frames = 0
    single_correct = 0
    single_voiced = 0
    single_confusion = 0
    all_speech_correct = 0
    missed_speech = 0
    false_alarm = 0

    for active, pred in zip(ref_active, pred_labels):
        n_active = len(active)
        if n_active == 0:
            if pred is not None:
                false_alarm += 1
            continue

        ref_speech += 1
        mapped_pred = label_mapping.get(pred) if pred is not None else None

        if pred is None:
            missed_speech += 1

        if n_active == 1:
            single_frames += 1
            only_ref = next(iter(active))
            if pred is not None:
                single_voiced += 1
                if mapped_pred == only_ref:
                    single_correct += 1
                    all_speech_correct += 1
                else:
                    single_confusion += 1
        else:
            overlap_frames += 1
            if mapped_pred is not None and mapped_pred in active:
                all_speech_correct += 1

    return DiarizationEvalMetrics(
        meeting_id=meeting_id,
        frame_step_sec=frame_step_sec,
        total_frames=n_frames,
        ref_speech_frames=ref_speech,
        single_speaker_frames=single_frames,
        overlap_frames=overlap_frames,
        overlap_rate=(overlap_frames / ref_speech) if ref_speech > 0 else 0.0,
        single_speaker_correct_frames=single_correct,
        single_speaker_voiced_frames=single_voiced,
        single_speaker_accuracy=(
            single_correct / single_frames if single_frames > 0 else 0.0
        ),
        single_speaker_voiced_accuracy=(
            single_correct / single_voiced if single_voiced > 0 else 0.0
        ),
        all_speech_correct_frames=all_speech_correct,
        all_speech_accuracy_any_overlap=(
            all_speech_correct / ref_speech if ref_speech > 0 else 0.0
        ),
        missed_speech_frames=missed_speech,
        missed_speech_rate=(missed_speech / ref_speech) if ref_speech > 0 else 0.0,
        false_alarm_frames=false_alarm,
        false_alarm_rate=(false_alarm / n_frames) if n_frames > 0 else 0.0,
        false_alarm_over_ref_speech=(
            false_alarm / ref_speech if ref_speech > 0 else 0.0
        ),
        speaker_confusion_frames=single_confusion,
        speaker_confusion_rate=(
            single_confusion / single_frames if single_frames > 0 else 0.0
        ),
        label_mapping=label_mapping,
        diarization_runtime_sec=diarization_runtime_sec,
    )


def aggregate_diarization_metrics(
    per_meeting: Sequence[DiarizationEvalMetrics],
) -> DiarizationEvalMetrics:
    """Aggregate frame-weighted diarization metrics across all held-out test meetings."""
    if not per_meeting:
        return evaluate_speaker_turns([], [], meeting_id="CORPUS")

    total_frames = sum(m.total_frames for m in per_meeting)
    ref_speech = sum(m.ref_speech_frames for m in per_meeting)
    single_frames = sum(m.single_speaker_frames for m in per_meeting)
    overlap_frames = sum(m.overlap_frames for m in per_meeting)
    single_correct = sum(m.single_speaker_correct_frames for m in per_meeting)
    single_voiced = sum(m.single_speaker_voiced_frames for m in per_meeting)
    all_correct = sum(m.all_speech_correct_frames for m in per_meeting)
    missed = sum(m.missed_speech_frames for m in per_meeting)
    false_alarm = sum(m.false_alarm_frames for m in per_meeting)
    confusion = sum(m.speaker_confusion_frames for m in per_meeting)
    runtime = sum(m.diarization_runtime_sec for m in per_meeting)

    return DiarizationEvalMetrics(
        meeting_id="CORPUS",
        frame_step_sec=per_meeting[0].frame_step_sec,
        total_frames=total_frames,
        ref_speech_frames=ref_speech,
        single_speaker_frames=single_frames,
        overlap_frames=overlap_frames,
        overlap_rate=(overlap_frames / ref_speech) if ref_speech > 0 else 0.0,
        single_speaker_correct_frames=single_correct,
        single_speaker_voiced_frames=single_voiced,
        single_speaker_accuracy=(
            single_correct / single_frames if single_frames > 0 else 0.0
        ),
        single_speaker_voiced_accuracy=(
            single_correct / single_voiced if single_voiced > 0 else 0.0
        ),
        all_speech_correct_frames=all_correct,
        all_speech_accuracy_any_overlap=(
            all_correct / ref_speech if ref_speech > 0 else 0.0
        ),
        missed_speech_frames=missed,
        missed_speech_rate=(missed / ref_speech) if ref_speech > 0 else 0.0,
        false_alarm_frames=false_alarm,
        false_alarm_rate=(false_alarm / total_frames) if total_frames > 0 else 0.0,
        false_alarm_over_ref_speech=(
            false_alarm / ref_speech if ref_speech > 0 else 0.0
        ),
        speaker_confusion_frames=confusion,
        speaker_confusion_rate=(
            confusion / single_frames if single_frames > 0 else 0.0
        ),
        label_mapping={},
        diarization_runtime_sec=runtime,
    )


# ---------------------------------------------------------------------------
# Held-Out 8-Meeting Test Suite Runner + Caching + Submission Report Writer
# ---------------------------------------------------------------------------


def _serialize_chunks(chunks: Sequence[ASRChunkResult]) -> list[dict[str, Any]]:
    return [
        {
            "start": round(float(c.start), 4),
            "end": round(float(c.end), 4),
            "text": c.text,
            "language": c.language,
            "language_name": c.language_name,
            "language_confidence": c.language_confidence,
        }
        for c in chunks
    ]


def _deserialize_chunks(items: Sequence[dict[str, Any]]) -> list[ASRChunkResult]:
    return [
        ASRChunkResult(
            start=float(d["start"]),
            end=float(d["end"]),
            text=str(d["text"]),
            language=str(d.get("language", "en")),
            language_name=str(d.get("language_name", "English")),
            language_confidence=d.get("language_confidence"),
        )
        for d in items
    ]


def _run_or_load_cached_asr(
    cache_path: Path,
    meeting_id: str,
    model_tag: str,
    asr_backend: ASRBackend,
    samples: np.ndarray,
    sample_rate: int,
    vad_segments: Sequence[TimeSegment],
    reference_text: str,
    force_rerun: bool = False,
) -> dict[str, Any]:
    if not force_rerun and cache_path.is_file():
        logger.info("Loaded cached %s ASR prediction for %s", model_tag, meeting_id)
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        # Recompute WER breakdown freshly against reference so normalization stays consistent
        wb = compute_word_errors(reference_text, cached["hypothesis_text"], normalize=True)
        cached["wer_breakdown"] = wb.to_dict()
        return cached

    t0 = time.perf_counter()
    chunks = asr_backend.transcribe_segments(
        samples=samples,
        sample_rate=sample_rate,
        segments=vad_segments,
    )
    runtime_sec = round(time.perf_counter() - t0, 4)
    hypothesis_text = " ".join(c.text.strip() for c in chunks if c.text.strip()).strip()
    wb = compute_word_errors(reference_text, hypothesis_text, normalize=True)

    payload = {
        "meeting_id": meeting_id,
        "model_tag": model_tag,
        "model_id": asr_backend.model_id,
        "num_vad_chunks": len(vad_segments),
        "asr_runtime_sec": runtime_sec,
        "hypothesis_text": hypothesis_text,
        "chunks": _serialize_chunks(chunks),
        "wer_breakdown": wb.to_dict(),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# MeetingAI Held-Out Test Evaluation Report",
        "",
        "## 1. Evaluation Protocol",
        f"- **Test Meetings ({len(summary['test_meetings'])}):** `{', '.join(summary['test_meetings'])}`",
        f"- **Baseline ASR Model:** `{summary['asr']['baseline_model_id']}`",
        f"- **Fine-Tuned ASR Model:** `{summary['asr'].get('finetuned_model_id') or 'N/A'}`",
        f"- **Text Normalization:** Whisper `EnglishTextNormalizer` (applied identically to references and both models).",
        "- **Fairness Guarantee:** Identical energy-based VAD segments (`<=30s`) and identical decoding parameters; test XML annotations are used **strictly for evaluation**, never as model input.",
        "",
        "## 2. Held-Out Test ASR Results (Baseline vs. Fine-Tuned)",
        "",
    ]

    has_ft = summary["asr"].get("finetuned_corpus") is not None
    if has_ft:
        lines.extend(
            [
                "| Meeting | Ref Words | Baseline WER (%) | Fine-Tuned WER (%) | Abs Δ WER (pp) | Baseline Time (s) | Fine-Tuned Time (s) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in summary["asr"]["per_meeting"]:
            b = m["baseline"]
            f = m["finetuned"]
            delta_pp = round(b["wer_breakdown"]["wer_pct"] - f["wer_breakdown"]["wer_pct"], 2)
            lines.append(
                f"| `{m['meeting_id']}` | {b['wer_breakdown']['ref_words']} "
                f"| {b['wer_breakdown']['wer_pct']:.2f}% "
                f"| {f['wer_breakdown']['wer_pct']:.2f}% "
                f"| {delta_pp:+.2f} "
                f"| {b['asr_runtime_sec']:.2f} "
                f"| {f['asr_runtime_sec']:.2f} |"
            )
        bc = summary["asr"]["baseline_corpus"]
        fc = summary["asr"]["finetuned_corpus"]
        imp = summary["asr"]["improvement"]
        lines.append(
            f"| **CORPUS (word-weighted)** | **{bc['ref_words']}** "
            f"| **{bc['wer_pct']:.2f}%** "
            f"| **{fc['wer_pct']:.2f}%** "
            f"| **{imp['absolute_wer_reduction_pp']:+.2f}** "
            f"| **{summary['asr']['baseline_total_runtime_sec']:.2f}** "
            f"| **{summary['asr']['finetuned_total_runtime_sec']:.2f}** |"
        )
        lines.extend(
            [
                "",
                f"- **Corpus-Level WER Reduction:** `{imp['absolute_wer_reduction_pp']:+.2f}` percentage points (`{imp['relative_wer_reduction_pct']:+.2f}%` relative).",
            ]
        )
    else:
        lines.extend(
            [
                "| Meeting | Ref Words | Baseline WER (%) | Baseline Time (s) |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for m in summary["asr"]["per_meeting"]:
            b = m["baseline"]
            lines.append(
                f"| `{m['meeting_id']}` | {b['wer_breakdown']['ref_words']} "
                f"| {b['wer_breakdown']['wer_pct']:.2f}% "
                f"| {b['asr_runtime_sec']:.2f} |"
            )
        bc = summary["asr"]["baseline_corpus"]
        lines.append(
            f"| **CORPUS (word-weighted)** | **{bc['ref_words']}** "
            f"| **{bc['wer_pct']:.2f}%** "
            f"| **{summary['asr']['baseline_total_runtime_sec']:.2f}** |"
        )

    diar = summary.get("diarization")
    if diar and diar.get("per_meeting"):
        lines.extend(
            [
                "",
                f"## 3. Speaker Diarization Evaluation (`k = {diar['num_speakers']}`, Hungarian Label Matching)",
                "",
                "| Meeting | Single-Spk Acc (%) | Voiced Single-Spk Acc (%) | All-Speech Acc w/ Overlap (%) | Ref Overlap (%) | Missed Speech (%) | False Alarm (%) | Time (s) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for dm in diar["per_meeting"]:
            lines.append(
                f"| `{dm['meeting_id']}` "
                f"| {dm['single_speaker_accuracy_pct']:.2f}% "
                f"| {dm['single_speaker_voiced_accuracy_pct']:.2f}% "
                f"| {dm['all_speech_accuracy_any_overlap_pct']:.2f}% "
                f"| {dm['overlap_rate_pct']:.2f}% "
                f"| {dm['missed_speech_rate_pct']:.2f}% "
                f"| {dm['false_alarm_rate_pct']:.2f}% "
                f"| {dm['diarization_runtime_sec']:.2f} |"
            )
        dc = diar["corpus"]
        lines.append(
            f"| **CORPUS (frame-weighted)** "
            f"| **{dc['single_speaker_accuracy_pct']:.2f}%** "
            f"| **{dc['single_speaker_voiced_accuracy_pct']:.2f}%** "
            f"| **{dc['all_speech_accuracy_any_overlap_pct']:.2f}%** "
            f"| **{dc['overlap_rate_pct']:.2f}%** "
            f"| **{dc['missed_speech_rate_pct']:.2f}%** "
            f"| **{dc['false_alarm_rate_pct']:.2f}%** "
            f"| **{dc['diarization_runtime_sec']:.2f}** |"
        )
        lines.extend(
            [
                "",
                "### Overlapping Speech Handling",
                diar["overlap_handling_note"],
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _breakdown_from_dict(d: dict[str, Any]) -> WERBreakdown:
    return WERBreakdown(
        wer=float(d["wer"]),
        edits=int(d["edits"]),
        substitutions=int(d["substitutions"]),
        deletions=int(d["deletions"]),
        insertions=int(d["insertions"]),
        hits=int(d["hits"]),
        ref_words=int(d["ref_words"]),
        hyp_words=int(d["hyp_words"]),
    )


def evaluate_test_suite(
    audio_dir: str | Path,
    annotations_dir: str | Path,
    results_dir: str | Path,
    config: MeetingAIConfig | None = None,
    finetuned_checkpoint: str | Path | None = None,
    cache_dir: str | Path | None = None,
    meetings: Sequence[str] | None = None,
    skip_diarization: bool = False,
    force_rerun: bool = False,
    example_transcript_meetings: Sequence[str] | None = None,
    baseline_asr: ASRBackend | None = None,
    finetuned_asr: ASRBackend | None = None,
    embedder: SpeakerEmbedder | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Run fair held-out test evaluation (ASR + Hungarian diarization) and write artifacts."""
    cfg = config or MeetingAIConfig()
    audio_root = Path(audio_dir)
    ann_root = Path(annotations_dir)
    out_root = Path(results_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cache_dir) if cache_dir is not None else out_root / "eval_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    test_meetings = (
        list(meetings) if meetings is not None else list(cfg.ami.splits.test_meetings)
    )
    if example_transcript_meetings is None:
        # Export one representative transcript from each held-out test session (ES2004a, ES2014a)
        example_set = {m for m in ("ES2004a", "ES2014a") if m in test_meetings}
        if not example_set and test_meetings:
            example_set = {test_meetings[0]}
    else:
        example_set = set(example_transcript_meetings)

    # 1. Write fixed split IDs artifact (Section 7)
    (out_root / "split_ids.json").write_text(
        json.dumps(cfg.ami.splits.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    # 2. Instantiate ASR backends lazily (identical decoding config)
    base_backend: ASRBackend = baseline_asr or WhisperASR(
        model_mode="baseline",
        config=cfg.asr,
        device=device,
    )
    ft_backend: ASRBackend | None = finetuned_asr
    if ft_backend is None and finetuned_checkpoint is not None:
        ft_backend = WhisperASR(
            model_mode="finetuned",
            config=cfg.asr,
            finetuned_checkpoint=finetuned_checkpoint,
            device=device,
        )

    diarizer: SpeakerDiarizer | None = (
        None
        if skip_diarization
        else SpeakerDiarizer(
            config=cfg.diarization,
            embedder=embedder,
            device=device,
        )
    )

    per_meeting_asr: list[dict[str, Any]] = []
    baseline_breakdowns: list[WERBreakdown] = []
    finetuned_breakdowns: list[WERBreakdown] = []
    per_meeting_diar: list[DiarizationEvalMetrics] = []
    example_dir = out_root / "example_transcripts"

    test_k = int(cfg.evaluation.test_num_speakers)
    frame_step = float(cfg.evaluation.diarization_frame_step_sec)

    for meeting_id in test_meetings:
        wav_path = audio_root / f"{meeting_id}.Mix-Headset.wav"
        logger.info("Evaluating held-out test meeting: %s", meeting_id)

        # Load audio & compute IDENTICAL energy-based VAD segments (no XML input!)
        loaded = load_audio(wav_path, config=cfg.audio)
        t_vad = time.perf_counter()
        vad_res = detect_speech_segments(
            samples=loaded.samples,
            sample_rate=loaded.sample_rate,
            config=cfg.vad,
        )
        vad_runtime_sec = round(time.perf_counter() - t_vad, 4)

        # Load reference transcript & segments strictly for scoring
        ref_text = build_meeting_reference_text(
            meeting_id=meeting_id,
            annotations_dir=ann_root,
            speakers=cfg.ami.speakers,
        )
        ref_segments = parse_meeting_annotations(
            meeting_id=meeting_id,
            annotations_dir=ann_root,
            speakers=cfg.ami.speakers,
            audio_path=str(wav_path),
        )

        # Baseline ASR
        base_entry = _run_or_load_cached_asr(
            cache_path=cache_root / f"baseline_{meeting_id}.json",
            meeting_id=meeting_id,
            model_tag="baseline",
            asr_backend=base_backend,
            samples=loaded.samples,
            sample_rate=loaded.sample_rate,
            vad_segments=vad_res.segments,
            reference_text=ref_text,
            force_rerun=force_rerun,
        )
        baseline_breakdowns.append(_breakdown_from_dict(base_entry["wer_breakdown"]))

        # Fine-tuned ASR (using identical VAD segments)
        ft_entry: dict[str, Any] | None = None
        if ft_backend is not None:
            ft_entry = _run_or_load_cached_asr(
                cache_path=cache_root / f"finetuned_{meeting_id}.json",
                meeting_id=meeting_id,
                model_tag="finetuned",
                asr_backend=ft_backend,
                samples=loaded.samples,
                sample_rate=loaded.sample_rate,
                vad_segments=vad_res.segments,
                reference_text=ref_text,
                force_rerun=force_rerun,
            )
            finetuned_breakdowns.append(_breakdown_from_dict(ft_entry["wer_breakdown"]))

        per_meeting_asr.append(
            {
                "meeting_id": meeting_id,
                "duration_sec": round(loaded.duration_sec, 2),
                "vad_chunks": len(vad_res.segments),
                "vad_runtime_sec": vad_runtime_sec,
                "baseline": {
                    "wer_breakdown": base_entry["wer_breakdown"],
                    "asr_runtime_sec": base_entry["asr_runtime_sec"],
                },
                "finetuned": (
                    {
                        "wer_breakdown": ft_entry["wer_breakdown"],
                        "asr_runtime_sec": ft_entry["asr_runtime_sec"],
                    }
                    if ft_entry is not None
                    else None
                ),
            }
        )

        # Speaker diarization evaluation (k=4, Hungarian label matching)
        pred_turns: list[SpeakerTurn] = []
        if diarizer is not None:
            diar_cache_path = cache_root / f"diarization_{meeting_id}.json"
            if not force_rerun and diar_cache_path.is_file():
                cached_diar = json.loads(diar_cache_path.read_text(encoding="utf-8"))
                pred_turns = [
                    SpeakerTurn(
                        speaker=t["speaker"],
                        start=float(t["start"]),
                        end=float(t["end"]),
                    )
                    for t in cached_diar["turns"]
                ]
                diar_runtime = float(cached_diar["diarization_runtime_sec"])
            else:
                t_diar = time.perf_counter()
                diar_res = diarizer.diarize(
                    samples=loaded.samples,
                    sample_rate=loaded.sample_rate,
                    vad_segments=vad_res.segments,
                    num_speakers=test_k,
                )
                diar_runtime = round(time.perf_counter() - t_diar, 4)
                pred_turns = diar_res.turns
                diar_cache_path.write_text(
                    json.dumps(
                        {
                            "meeting_id": meeting_id,
                            "num_speakers": test_k,
                            "diarization_runtime_sec": diar_runtime,
                            "turns": [t.to_dict() for t in pred_turns],
                            "warnings": diar_res.warnings,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

            diar_metrics = evaluate_speaker_turns(
                predicted_turns=pred_turns,
                reference_segments=ref_segments,
                meeting_id=meeting_id,
                frame_step_sec=frame_step,
                total_duration_sec=loaded.duration_sec,
                diarization_runtime_sec=diar_runtime,
            )
            per_meeting_diar.append(diar_metrics)

        # Export Section 7 example transcripts (TXT & JSON)
        if meeting_id in example_set:
            example_dir.mkdir(parents=True, exist_ok=True)
            for tag, entry_data in (("baseline", base_entry), ("finetuned", ft_entry)):
                if entry_data is None:
                    continue
                chunks = _deserialize_chunks(entry_data["chunks"])
                aligned, align_warns = align_transcript_to_speakers(
                    asr_chunks=chunks,
                    speaker_turns=pred_turns,
                    include_overlap_warning=True,
                )
                pipe_res = PipelineResult(
                    status="ok" if aligned else "no_speech",
                    metadata={
                        "meeting_id": meeting_id,
                        "model_mode": tag,
                        "model_id": entry_data["model_id"],
                        "duration_sec": round(loaded.duration_sec, 2),
                        "asr_runtime_sec": entry_data["asr_runtime_sec"],
                        "wer_pct": entry_data["wer_breakdown"]["wer_pct"],
                    },
                    vad_segments=vad_res.segments,
                    speaker_turns=pred_turns,
                    transcript=aligned,
                    warnings=align_warns,
                )
                pipe_res.export_txt(example_dir / f"{meeting_id}_{tag}.txt")
                pipe_res.export_json(example_dir / f"{meeting_id}_{tag}.json")

    # 3. Aggregate corpus-level metrics
    baseline_corpus = compute_corpus_wer(baseline_breakdowns)
    baseline_total_rt = round(
        sum(m["baseline"]["asr_runtime_sec"] for m in per_meeting_asr), 4
    )

    finetuned_corpus: WERBreakdown | None = None
    finetuned_total_rt: float | None = None
    improvement: dict[str, float] | None = None
    if finetuned_breakdowns:
        finetuned_corpus = compute_corpus_wer(finetuned_breakdowns)
        finetuned_total_rt = round(
            sum(
                m["finetuned"]["asr_runtime_sec"]
                for m in per_meeting_asr
                if m["finetuned"] is not None
            ),
            4,
        )
        abs_drop = baseline_corpus.wer_pct - finetuned_corpus.wer_pct
        rel_drop = (
            (abs_drop / baseline_corpus.wer_pct) * 100.0
            if baseline_corpus.wer_pct > 0.0
            else 0.0
        )
        improvement = {
            "absolute_wer_reduction_pp": round(abs_drop, 4),
            "relative_wer_reduction_pct": round(rel_drop, 4),
        }

    diar_summary: dict[str, Any] | None = None
    if per_meeting_diar:
        corpus_diar = aggregate_diarization_metrics(per_meeting_diar)
        diar_summary = {
            "num_speakers": test_k,
            "frame_step_sec": frame_step,
            "corpus": corpus_diar.to_dict(),
            "per_meeting": [m.to_dict() for m in per_meeting_diar],
            "overlap_handling_note": OVERLAP_HANDLING_NOTE,
        }

    summary: dict[str, Any] = {
        "test_meetings": test_meetings,
        "splits": cfg.ami.splits.to_dict(),
        "vad_config": asdict(cfg.vad),
        "asr_config": asdict(cfg.asr),
        "asr": {
            "baseline_model_id": base_backend.model_id,
            "finetuned_model_id": ft_backend.model_id if ft_backend is not None else None,
            "baseline_corpus": baseline_corpus.to_dict(),
            "finetuned_corpus": (
                finetuned_corpus.to_dict() if finetuned_corpus is not None else None
            ),
            "improvement": improvement,
            "baseline_total_runtime_sec": baseline_total_rt,
            "finetuned_total_runtime_sec": finetuned_total_rt,
            "per_meeting": per_meeting_asr,
        },
        "diarization": diar_summary,
    }

    (out_root / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_md = _render_markdown_report(summary)
    (out_root / "evaluation_report.md").write_text(report_md, encoding="utf-8")

    return summary


# ---------------------------------------------------------------------------
# Validation-Only Energy VAD Sensitivity Tuning (Zero Test Leakage)
# ---------------------------------------------------------------------------


def load_vad_config_json(path: str | Path) -> VADConfig:
    """Load a `VADConfig` from `best_vad_config.json` or a flat JSON config file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"VAD config JSON not found: {cfg_path}")
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"VAD config JSON must be an object: {cfg_path}")
    raw_vad = payload.get("vad_config", payload)
    if not isinstance(raw_vad, dict):
        raise ValueError(f"`vad_config` entry must be a JSON object in {cfg_path}")

    valid_fields = set(VADConfig.__dataclass_fields__.keys())
    unknown = set(raw_vad.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown VADConfig keys in {cfg_path}: {sorted(unknown)}")
    return VADConfig(**raw_vad)


def _segments_to_frame_mask(
    intervals: Sequence[tuple[float, float]],
    n_frames: int,
    frame_step_sec: float,
) -> np.ndarray:
    mask = np.zeros(n_frames, dtype=bool)
    for s_t, e_t in intervals:
        if e_t <= s_t or e_t <= 0.0:
            continue
        i0 = max(0, int(math.ceil(s_t / frame_step_sec - 0.5 - 1e-12)))
        i1 = min(n_frames, int(math.ceil(e_t / frame_step_sec - 0.5 - 1e-12)))
        if i1 > i0:
            mask[i0:i1] = True
    return mask


@dataclass(frozen=True)
class VADTuningCandidate:
    """Frame-level validation speech-detection metrics for one `VADConfig` candidate."""

    vad_config: VADConfig
    missed_speech_rate: float
    false_alarm_rate: float
    precision: float
    recall: float
    speech_f1: float
    total_chunks: int
    ref_speech_frames: int
    total_frames: int
    is_baseline: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_baseline": self.is_baseline,
            "missed_speech_rate_pct": round(self.missed_speech_rate * 100.0, 2),
            "false_alarm_rate_pct": round(self.false_alarm_rate * 100.0, 2),
            "precision_pct": round(self.precision * 100.0, 2),
            "recall_pct": round(self.recall * 100.0, 2),
            "speech_f1_pct": round(self.speech_f1 * 100.0, 2),
            "total_chunks": int(self.total_chunks),
            "ref_speech_frames": int(self.ref_speech_frames),
            "total_frames": int(self.total_frames),
            "vad_config": asdict(self.vad_config),
        }


def format_vad_tuning_table(
    baseline: VADTuningCandidate,
    top_candidates: Sequence[VADTuningCandidate],
) -> str:
    """Format a concise comparison table of Missed Speech, False Alarm, and Speech F1."""
    header = (
        f"{'Rank':<6} {'Pctl':>5} {'Mult':>5} {'Floor':>7} {'Hang':>5} {'MinS':>5} "
        f"{'Missed%':>8} {'FA%':>7} {'F1%':>7} {'Chunks':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    def _row(label: str, c: VADTuningCandidate) -> str:
        vc = c.vad_config
        return (
            f"{label:<6} {vc.adaptive_percentile:>5.1f} {vc.adaptive_multiplier:>5.2f} "
            f"{vc.adaptive_min_floor:>7.4f} {vc.hangover_sec:>5.2f} {vc.min_speech_sec:>5.2f} "
            f"{c.missed_speech_rate * 100.0:>8.2f} {c.false_alarm_rate * 100.0:>7.2f} "
            f"{c.speech_f1 * 100.0:>7.2f} {c.total_chunks:>7d}"
        )

    lines.append(_row("BASE", baseline))
    lines.append(sep)
    for idx, cand in enumerate(top_candidates, start=1):
        lines.append(_row(f"#{idx}", cand))
    return "\n".join(lines)


def tune_vad_on_validation(
    audio_dir: str | Path,
    annotations_dir: str | Path,
    output_path: str | Path | None = None,
    config: MeetingAIConfig | None = None,
    meetings: Sequence[str] | None = None,
    percentiles: Sequence[float] = (5.0, 10.0),
    multipliers: Sequence[float] = (1.4, 1.8, 2.2),
    min_floors: Sequence[float] = (0.001, 0.002, 0.003),
    hangovers: Sequence[float] = (0.20, 0.25),
    min_speech_secs: Sequence[float] = (0.15, 0.20),
    max_false_alarm_rate: float = 0.15,
    top_k: int = 10,
) -> dict[str, Any]:
    """Sweep `VADConfig` strictly on Validation meetings (never Test) and export winner."""
    cfg = config or MeetingAIConfig()
    audio_root = Path(audio_dir)
    ann_root = Path(annotations_dir)

    val_meetings = (
        list(meetings) if meetings is not None else list(cfg.ami.splits.val_meetings)
    )
    if not val_meetings:
        raise ValueError("No validation meetings provided for VAD tuning.")

    # Strict zero-leakage guard: refuse any held-out test meeting or session
    test_meetings = set(cfg.ami.splits.test_meetings)
    test_sessions = set(cfg.ami.splits.test_sessions)
    leaked = [
        m
        for m in val_meetings
        if m in test_meetings or (len(m) >= 2 and m[:-1] in test_sessions)
    ]
    if leaked:
        raise ValueError(
            f"Refusing to tune VAD on held-out test meeting(s): {sorted(leaked)}"
        )

    frame_step = float(cfg.evaluation.diarization_frame_step_sec)
    base_vad = replace(cfg.vad, threshold_mode="adaptive")

    # Preload audio, short-frame RMS energies, and reference 100 ms speech masks ONCE
    precomputed: list[tuple[str, np.ndarray, np.ndarray, float, np.ndarray]] = []
    for meeting_id in val_meetings:
        wav_path = audio_root / f"{meeting_id}.Mix-Headset.wav"
        loaded = load_audio(wav_path, config=cfg.audio)
        frame_energies, frame_times = compute_frame_rms(
            loaded.samples,
            sample_rate=loaded.sample_rate,
            frame_length_ms=base_vad.frame_length_ms,
            hop_length_ms=base_vad.hop_length_ms,
        )
        ref_segments = parse_meeting_annotations(
            meeting_id=meeting_id,
            annotations_dir=ann_root,
            speakers=cfg.ami.speakers,
            audio_path=str(wav_path),
        )
        ref_intervals = [
            (float(s.start_time), float(s.end_time))
            for s in ref_segments
            if s.end_time > s.start_time and s.start_time >= 0.0
        ]
        max_ref_end = max((e for _, e in ref_intervals), default=0.0)
        horizon = max(loaded.duration_sec, max_ref_end)
        n_frames = max(1, int(math.ceil(horizon / frame_step)))
        ref_mask = _segments_to_frame_mask(ref_intervals, n_frames, frame_step)
        precomputed.append(
            (meeting_id, frame_energies, frame_times, loaded.duration_sec, ref_mask)
        )

    def _score_candidate(vad_cfg: VADConfig, is_baseline: bool = False) -> VADTuningCandidate:
        tp = fp = fn = total_frames = ref_speech_frames = total_chunks = 0
        for _, f_eng, f_times, dur_sec, ref_mask in precomputed:
            vad_res = detect_speech_segments_from_energies(
                frame_energies=f_eng,
                frame_times=f_times,
                total_duration=dur_sec,
                config=vad_cfg,
            )
            total_chunks += len(vad_res.segments)
            pred_intervals = [(s.start, s.end) for s in vad_res.segments]
            pred_mask = _segments_to_frame_mask(pred_intervals, ref_mask.size, frame_step)

            tp += int(np.sum(ref_mask & pred_mask))
            fp += int(np.sum((~ref_mask) & pred_mask))
            fn += int(np.sum(ref_mask & (~pred_mask)))
            ref_speech_frames += int(np.sum(ref_mask))
            total_frames += int(ref_mask.size)

        missed_rate = (fn / ref_speech_frames) if ref_speech_frames > 0 else 0.0
        fa_rate = (fp / total_frames) if total_frames > 0 else 0.0
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        speech_f1 = (
            (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        )
        return VADTuningCandidate(
            vad_config=vad_cfg,
            missed_speech_rate=missed_rate,
            false_alarm_rate=fa_rate,
            precision=precision,
            recall=recall,
            speech_f1=speech_f1,
            total_chunks=total_chunks,
            ref_speech_frames=ref_speech_frames,
            total_frames=total_frames,
            is_baseline=is_baseline,
        )

    baseline_result = _score_candidate(base_vad, is_baseline=True)

    # Deduplicate candidate parameter tuples while always including the baseline config
    seen_keys: set[tuple[float, float, float, float, float]] = set()
    candidate_configs: list[tuple[VADConfig, bool]] = []

    base_key = (
        float(base_vad.adaptive_percentile),
        float(base_vad.adaptive_multiplier),
        float(base_vad.adaptive_min_floor),
        float(base_vad.hangover_sec),
        float(base_vad.min_speech_sec),
    )
    seen_keys.add(base_key)
    candidate_configs.append((base_vad, True))

    for pctl, mult, floor, hang, min_s in itertools.product(
        percentiles, multipliers, min_floors, hangovers, min_speech_secs
    ):
        key = (float(pctl), float(mult), float(floor), float(hang), float(min_s))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        candidate_configs.append(
            (
                replace(
                    base_vad,
                    adaptive_percentile=float(pctl),
                    adaptive_multiplier=float(mult),
                    adaptive_min_floor=float(floor),
                    hangover_sec=float(hang),
                    min_speech_sec=float(min_s),
                ),
                False,
            )
        )

    scored: list[VADTuningCandidate] = [baseline_result]
    for cand_cfg, is_base in candidate_configs[1:]:
        scored.append(_score_candidate(cand_cfg, is_baseline=is_base))

    eligible = [c for c in scored if c.false_alarm_rate <= max_false_alarm_rate + 1e-9]
    pool = eligible if eligible else scored
    pool.sort(
        key=lambda c: (
            -c.speech_f1,
            c.missed_speech_rate,
            c.false_alarm_rate,
        )
    )
    best = pool[0]
    top_list = pool[: max(1, int(top_k))]
    table_text = format_vad_tuning_table(baseline_result, top_list)

    payload: dict[str, Any] = {
        "validation_meetings": val_meetings,
        "selection_metric": "speech_f1",
        "max_false_alarm_rate": float(max_false_alarm_rate),
        "candidates_evaluated": len(scored),
        "baseline_metrics": baseline_result.to_dict(),
        "best_metrics": best.to_dict(),
        "vad_config": asdict(best.vad_config),
        "top_candidates": [c.to_dict() for c in top_list],
        "comparison_table": table_text,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return payload
