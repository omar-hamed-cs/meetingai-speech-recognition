"""Timestamp-overlap transcript-to-speaker alignment and chronological ordering."""

from __future__ import annotations

import re
from typing import Sequence

from meetingai.asr import ASRChunkResult
from meetingai.schemas import SpeakerTurn, TimeSegment, TranscriptEntry

SIMULTANEOUS_SPEECH_WARNING = (
    "Simultaneous speech separation is not performed; overlapping speech is "
    "assigned to the dominant overlapping speaker."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;،؛:])\s+")


def _best_speaker_for_interval(
    interval: TimeSegment,
    speaker_turns: Sequence[SpeakerTurn],
) -> tuple[str, float]:
    """Assign `interval` to the speaker with maximum time overlap (nearest turn fallback)."""
    if not speaker_turns:
        return "Speaker 1", 0.0

    overlap_by_speaker: dict[str, float] = {}
    for turn in speaker_turns:
        ov = interval.overlap_duration(turn.to_segment())
        if ov > 0.0:
            overlap_by_speaker[turn.speaker] = overlap_by_speaker.get(turn.speaker, 0.0) + ov

    if overlap_by_speaker:
        best_speaker, best_ov = max(
            overlap_by_speaker.items(),
            key=lambda kv: (kv[1], kv[0]),
        )
        ratio = min(1.0, best_ov / max(interval.duration, 1e-6))
        return best_speaker, ratio

    # Fallback when interval falls inside a brief unvoiced/collar gap: pick nearest turn
    mid = 0.5 * (interval.start + interval.end)
    nearest = min(
        speaker_turns,
        key=lambda t: min(abs(mid - t.start), abs(mid - t.end), abs(mid - 0.5 * (t.start + t.end))),
    )
    return nearest.speaker, 0.0


def _split_into_clauses(text: str, target_parts: int) -> list[str]:
    """Split text cleanly at sentence/clause boundaries (or balanced words if needed)."""
    stripped = text.strip()
    if not stripped or target_parts <= 1:
        return [stripped] if stripped else []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    if len(sentences) >= target_parts:
        return sentences

    # Refine longer sentences on clause punctuation (, ; :)
    clauses: list[str] = []
    for sent in sentences:
        parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(sent) if p.strip()]
        clauses.extend(parts)
    if len(clauses) >= 2:
        return clauses

    # Last resort: only split on word boundaries if there are enough words to stay meaningful
    words = stripped.split()
    if len(words) < max(4, 2 * target_parts):
        return [stripped]

    pieces: list[str] = []
    n_words = len(words)
    for i in range(target_parts):
        lo = (i * n_words) // target_parts
        hi = ((i + 1) * n_words) // target_parts
        if hi > lo:
            pieces.append(" ".join(words[lo:hi]))
    return pieces if pieces else [stripped]


def _allocate_clause_intervals(
    clauses: Sequence[str],
    start: float,
    end: float,
) -> list[tuple[str, TimeSegment]]:
    """Allocate contiguous sub-intervals across `[start, end]` proportional to char length."""
    if not clauses:
        return []
    if len(clauses) == 1:
        return [(clauses[0], TimeSegment(start=start, end=end))]

    weights = [max(1, len(c)) for c in clauses]
    total_weight = float(sum(weights))
    duration = max(0.0, end - start)

    allocated: list[tuple[str, TimeSegment]] = []
    cursor = start
    for idx, (clause, w) in enumerate(zip(clauses, weights)):
        if idx == len(clauses) - 1:
            sub_end = end
        else:
            sub_end = min(end, cursor + duration * (w / total_weight))
        allocated.append((clause, TimeSegment(start=cursor, end=max(cursor, sub_end))))
        cursor = sub_end
    return allocated


def align_transcript_to_speakers(
    asr_chunks: Sequence[ASRChunkResult],
    speaker_turns: Sequence[SpeakerTurn],
    include_overlap_warning: bool = True,
) -> tuple[list[TranscriptEntry], list[str]]:
    """Align ASR chunks to speaker turns by timestamp overlap in chronological order.

    When a single ASR chunk spans multiple distinct speakers' turns, it is split along
    sentence/clause boundaries proportional to character length so each sub-utterance
    receives its dominant speaker; consecutive sub-utterances within the same chunk
    assigned to the same speaker are merged back cleanly.
    """
    ordered_chunks = sorted(
        (c for c in asr_chunks if c.text and c.text.strip()),
        key=lambda c: (c.start, c.end),
    )
    ordered_turns = sorted(speaker_turns, key=lambda t: (t.start, t.end))

    if not ordered_chunks:
        return [], []

    raw_entries: list[TranscriptEntry] = []
    for chunk in ordered_chunks:
        chunk_seg = TimeSegment(start=chunk.start, end=chunk.end)
        overlapping_turns = [
            t for t in ordered_turns if chunk_seg.overlaps(t.to_segment())
        ]
        distinct_speakers = {t.speaker for t in overlapping_turns}

        if len(distinct_speakers) <= 1:
            speaker, ratio = _best_speaker_for_interval(chunk_seg, ordered_turns)
            raw_entries.append(
                TranscriptEntry(
                    id=0,
                    start=chunk.start,
                    end=chunk.end,
                    speaker=speaker,
                    text=chunk.text.strip(),
                    language=chunk.language,
                    language_name=chunk.language_name,
                    language_confidence=chunk.language_confidence,
                    overlap_ratio=ratio,
                )
            )
            continue

        # Chunk spans >= 2 distinct speakers: split clauses proportionally and align each
        clauses = _split_into_clauses(chunk.text, target_parts=len(distinct_speakers))
        sub_allocations = _allocate_clause_intervals(clauses, chunk.start, chunk.end)

        chunk_entries: list[TranscriptEntry] = []
        for clause_text, sub_seg in sub_allocations:
            speaker, ratio = _best_speaker_for_interval(sub_seg, overlapping_turns)
            if chunk_entries and chunk_entries[-1].speaker == speaker:
                prev = chunk_entries[-1]
                prev_dur = max(prev.duration, 1e-6)
                sub_dur = max(sub_seg.duration, 1e-6)
                combined_ratio = (
                    prev.overlap_ratio * prev_dur + ratio * sub_dur
                ) / (prev_dur + sub_dur)
                chunk_entries[-1] = TranscriptEntry(
                    id=0,
                    start=prev.start,
                    end=sub_seg.end,
                    speaker=speaker,
                    text=f"{prev.text} {clause_text}".strip(),
                    language=chunk.language,
                    language_name=chunk.language_name,
                    language_confidence=chunk.language_confidence,
                    overlap_ratio=min(1.0, combined_ratio),
                )
            else:
                chunk_entries.append(
                    TranscriptEntry(
                        id=0,
                        start=sub_seg.start,
                        end=sub_seg.end,
                        speaker=speaker,
                        text=clause_text,
                        language=chunk.language,
                        language_name=chunk.language_name,
                        language_confidence=chunk.language_confidence,
                        overlap_ratio=ratio,
                    )
                )

        raw_entries.extend(chunk_entries)

    raw_entries.sort(key=lambda e: (e.start, e.end))
    for idx, entry in enumerate(raw_entries, start=1):
        entry.id = idx

    warnings_list = [SIMULTANEOUS_SPEECH_WARNING] if include_overlap_warning else []
    return raw_entries, warnings_list
