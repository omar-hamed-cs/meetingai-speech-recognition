"""AMI Meeting Corpus download, XML parsing, overlap filtering, and manifest generation.

Implements Section 2 and Section 5 data preparation using pure `xml.etree.ElementTree`:
- Idempotent, resumable downloading for the 60 Edinburgh Scenario `.Mix-Headset.wav`
  recordings (ES2002a-ES2016d) and AMI manual annotations v1.6.2.
- Document-order resolution of single-ID and `..` range `nite:child` `href` references.
- Strict cross-speaker overlap removal and duration filtering for Train/Val fine-tuning.
- Strict separation of Test annotations (`test.json` is evaluation-only).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import html
import json
import logging
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Iterable, Sequence
import xml.etree.ElementTree as ET
import zipfile

import requests

from meetingai.config import (
    AMIConfig,
    AMISplitConfig,
    DatasetPrepConfig,
    MeetingAIConfig,
)

logger = logging.getLogger(__name__)

NITE_NS = "http://nite.sourceforge.net/"
NITE_ID_ATTR = f"{{{NITE_NS}}}id"
NITE_CHILD_TAG = f"{{{NITE_NS}}}child"

_HREF_RANGE_RE = re.compile(r"#id\(([^)]+)\)\.\.id\(([^)]+)\)")
_HREF_SINGLE_RE = re.compile(r"#id\(([^)]+)\)$")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

_OPENING_PUNC = frozenset({"(", "[", "{", "$", "£", "€", "``"})
_CLOSING_PUNC = frozenset(
    {".", ",", "?", "!", ";", ":", "...", "…", ")", "]", "}", "%", "''"}
)
_CLITIC_PREFIXES = ("'", "’")
_CLITIC_TOKENS = frozenset({"n't", "n’t"})
_REQUIRED_ANNOTATION_DIRS = ("words", "segments", "corpusResources")


@dataclass(frozen=True)
class WordNode:
    """Single element from an AMI `*.words.xml` file in document order."""

    nite_id: str | None
    tag: str
    text: str
    start_time: float | None
    end_time: float | None
    is_punc: bool
    doc_index: int

    @property
    def is_word(self) -> bool:
        return self.tag == "w"


@dataclass(frozen=True)
class AMISegment:
    """A parsed speaker segment from an AMI meeting annotation."""

    meeting_id: str
    speaker: str
    segment_id: str
    start_time: float
    end_time: float
    text: str
    audio_path: str = ""
    has_lexical_text: bool = True

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "meeting_id": self.meeting_id,
            "speaker": self.speaker,
            "segment_id": self.segment_id,
            "start_time": round(float(self.start_time), 4),
            "end_time": round(float(self.end_time), 4),
            "duration": round(float(self.duration), 4),
            "text": self.text,
            "audio_path": self.audio_path,
        }


# ---------------------------------------------------------------------------
# XML parsing helpers (pure xml.etree.ElementTree)
# ---------------------------------------------------------------------------


def _local_tag(tag: str) -> str:
    """Strip `{namespace}` prefix from an ElementTree tag name."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _get_nite_id(elem: ET.Element) -> str | None:
    return elem.attrib.get(NITE_ID_ATTR) or elem.attrib.get("id")


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        parsed = float(stripped)
    except ValueError:
        return None
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return None
    return parsed


def _unescape_text(raw: str | None) -> str:
    if not raw:
        return ""
    # ElementTree already unescapes XML entities once; html.unescape handles any
    # double-encoded entities (e.g. &amp;#39;) cleanly.
    return html.unescape(raw).strip()


def _is_punctuation_token(text: str, punc_attr: str | None) -> bool:
    if punc_attr and punc_attr.strip().lower() == "true":
        return True
    return text in _CLOSING_PUNC or text in _OPENING_PUNC


def parse_words_xml(words_xml_path: str | Path) -> tuple[list[WordNode], dict[str, int]]:
    """Parse an AMI `*.words.xml` file in document order using `xml.etree.ElementTree`.

    Returns:
        `(nodes, id_to_index)` where `nodes` preserves exact XML document order
        (including non-lexical elements so ID ranges resolve accurately) and
        `id_to_index` maps `nite:id` -> index in `nodes`.
    """
    tree = ET.parse(words_xml_path)
    root = tree.getroot()

    nodes: list[WordNode] = []
    id_to_index: dict[str, int] = {}

    for idx, elem in enumerate(list(root)):
        nite_id = _get_nite_id(elem)
        tag = _local_tag(elem.tag)
        text = _unescape_text(elem.text) if tag == "w" else ""
        start_time = _parse_optional_float(elem.attrib.get("starttime"))
        end_time = _parse_optional_float(elem.attrib.get("endtime"))
        is_punc = tag == "w" and _is_punctuation_token(text, elem.attrib.get("punc"))

        node = WordNode(
            nite_id=nite_id,
            tag=tag,
            text=text,
            start_time=start_time,
            end_time=end_time,
            is_punc=is_punc,
            doc_index=idx,
        )
        nodes.append(node)
        if nite_id is not None:
            id_to_index[nite_id] = idx

    return nodes, id_to_index


def resolve_nite_href(
    href: str,
    nodes: Sequence[WordNode],
    id_to_index: dict[str, int],
) -> list[WordNode]:
    """Resolve a single-ID or `..` range NITE `href` in document order."""
    range_match = _HREF_RANGE_RE.search(href)
    if range_match:
        start_id, end_id = range_match.group(1), range_match.group(2)
        if start_id not in id_to_index or end_id not in id_to_index:
            logger.warning("Unresolved NITE range href: %s", href)
            return []
        start_idx = id_to_index[start_id]
        end_idx = id_to_index[end_id]
        if end_idx < start_idx:
            logger.warning(
                "Reversed NITE range href (%s: %d > %d)", href, start_idx, end_idx
            )
            return []
        return list(nodes[start_idx : end_idx + 1])

    single_match = _HREF_SINGLE_RE.search(href)
    if single_match:
        only_id = single_match.group(1)
        if only_id not in id_to_index:
            logger.warning("Unresolved NITE single href: %s", href)
            return []
        return [nodes[id_to_index[only_id]]]

    logger.warning("Unrecognized NITE href format: %s", href)
    return []


def reconstruct_text_from_nodes(nodes: Sequence[WordNode]) -> str:
    """Join `<w>` nodes with natural punctuation and contraction spacing.

    Non-lexical XML tags (`<vocalsound>`, `<gap>`, `<disfmarker>`, `<pause>`, etc.)
    are skipped automatically.
    """
    parts: list[str] = []
    attach_to_next = False

    for node in nodes:
        if not node.is_word or not node.text:
            continue
        token = node.text

        if token in _OPENING_PUNC:
            if parts and not attach_to_next:
                parts.append(" ")
            parts.append(token)
            attach_to_next = True
            continue

        is_clitic = (
            token.startswith(_CLITIC_PREFIXES)
            or token.lower() in _CLITIC_TOKENS
        )
        is_trailing_punc = token in _CLOSING_PUNC or (
            node.is_punc and not _HAS_ALNUM_RE.search(token)
        )

        if attach_to_next:
            parts.append(token)
            attach_to_next = False
        elif (is_trailing_punc or is_clitic) and parts:
            parts.append(token)
        else:
            if parts:
                parts.append(" ")
            parts.append(token)

    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _has_lexical_content(text: str) -> bool:
    return bool(_HAS_ALNUM_RE.search(text))


def _resolve_segment_times(
    word_nodes: Sequence[WordNode],
    seg_elem: ET.Element,
) -> tuple[float, float] | None:
    """Compute segment `(start_time, end_time)` from words or transcriber attributes."""
    word_starts = [
        n.start_time
        for n in word_nodes
        if n.is_word and n.start_time is not None and n.start_time >= 0.0
    ]
    word_ends = [
        n.end_time
        for n in word_nodes
        if n.is_word and n.end_time is not None and n.end_time >= 0.0
    ]
    if word_starts and word_ends:
        start_t, end_t = min(word_starts), max(word_ends)
        if 0.0 <= start_t < end_t:
            return start_t, end_t

    t_start = _parse_optional_float(seg_elem.attrib.get("transcriber_start"))
    t_end = _parse_optional_float(seg_elem.attrib.get("transcriber_end"))
    if t_start is not None and t_end is not None and 0.0 <= t_start < t_end:
        return t_start, t_end

    # Fallback: consider any timed node (e.g., vocalsound) so activity intervals are kept
    any_starts = [
        n.start_time for n in word_nodes if n.start_time is not None and n.start_time >= 0.0
    ]
    any_ends = [
        n.end_time for n in word_nodes if n.end_time is not None and n.end_time >= 0.0
    ]
    if any_starts and any_ends:
        start_t, end_t = min(any_starts), max(any_ends)
        if 0.0 <= start_t < end_t:
            return start_t, end_t

    return None


def parse_segments_xml(
    segments_xml_path: str | Path,
    words_xml_path: str | Path,
    meeting_id: str,
    speaker: str,
    audio_path: str = "",
) -> list[AMISegment]:
    """Parse one speaker's `*.segments.xml` + `*.words.xml` into `AMISegment` records."""
    nodes, id_to_index = parse_words_xml(words_xml_path)
    tree = ET.parse(segments_xml_path)
    root = tree.getroot()

    segments: list[AMISegment] = []
    for seg_idx, elem in enumerate(list(root)):
        if _local_tag(elem.tag) != "segment":
            continue

        segment_id = _get_nite_id(elem) or f"{meeting_id}.{speaker}.seg{seg_idx}"
        resolved_nodes: list[WordNode] = []
        for child in elem:
            if child.tag == NITE_CHILD_TAG or _local_tag(child.tag) == "child":
                href = child.attrib.get("href", "")
                if href:
                    resolved_nodes.extend(resolve_nite_href(href, nodes, id_to_index))

        bounds = _resolve_segment_times(resolved_nodes, elem)
        if bounds is None:
            continue
        start_time, end_time = bounds

        text = reconstruct_text_from_nodes(resolved_nodes)
        segments.append(
            AMISegment(
                meeting_id=meeting_id,
                speaker=speaker,
                segment_id=segment_id,
                start_time=start_time,
                end_time=end_time,
                text=text,
                audio_path=audio_path,
                has_lexical_text=_has_lexical_content(text),
            )
        )

    segments.sort(key=lambda s: (s.start_time, s.end_time, s.segment_id))
    return segments


def parse_meeting_annotations(
    meeting_id: str,
    annotations_dir: str | Path,
    speakers: Sequence[str] = ("A", "B", "C", "D"),
    audio_path: str = "",
) -> list[AMISegment]:
    """Parse all speaker segment/word XML pairs for a single AMI meeting."""
    ann_root = Path(annotations_dir)
    words_dir = ann_root / "words"
    segments_dir = ann_root / "segments"

    all_segments: list[AMISegment] = []
    for speaker in speakers:
        seg_file = segments_dir / f"{meeting_id}.{speaker}.segments.xml"
        words_file = words_dir / f"{meeting_id}.{speaker}.words.xml"
        if not seg_file.exists() or not words_file.exists():
            logger.warning(
                "Missing XML pair for %s speaker %s (%s / %s)",
                meeting_id,
                speaker,
                seg_file.name,
                words_file.name,
            )
            continue
        all_segments.extend(
            parse_segments_xml(
                segments_xml_path=seg_file,
                words_xml_path=words_file,
                meeting_id=meeting_id,
                speaker=speaker,
                audio_path=audio_path,
            )
        )

    all_segments.sort(key=lambda s: (s.start_time, s.end_time, s.speaker, s.segment_id))
    return all_segments


def build_meeting_reference_text(
    meeting_id: str,
    annotations_dir: str | Path,
    speakers: Sequence[str] = ("A", "B", "C", "D"),
) -> str:
    """Build chronological meeting-level reference text across all speakers (Test eval only)."""
    words_dir = Path(annotations_dir) / "words"
    segments_dir = Path(annotations_dir) / "segments"

    timed_entries: list[tuple[float, str, int, WordNode]] = []
    for speaker in speakers:
        words_file = words_dir / f"{meeting_id}.{speaker}.words.xml"
        seg_file = segments_dir / f"{meeting_id}.{speaker}.segments.xml"
        if not words_file.exists():
            continue
        nodes, id_to_index = parse_words_xml(words_file)

        if seg_file.exists():
            # Keep only words referenced by valid segments, anchored by word or segment time
            tree = ET.parse(seg_file)
            for seg_elem in list(tree.getroot()):
                if _local_tag(seg_elem.tag) != "segment":
                    continue
                seg_nodes: list[WordNode] = []
                for child in seg_elem:
                    if child.tag == NITE_CHILD_TAG or _local_tag(child.tag) == "child":
                        href = child.attrib.get("href", "")
                        if href:
                            seg_nodes.extend(resolve_nite_href(href, nodes, id_to_index))
                bounds = _resolve_segment_times(seg_nodes, seg_elem)
                fallback_time = bounds[0] if bounds else 0.0
                last_time = fallback_time
                for node in seg_nodes:
                    if not node.is_word or not node.text:
                        continue
                    t = node.start_time if node.start_time is not None else last_time
                    last_time = t
                    timed_entries.append((t, speaker, node.doc_index, node))
        else:
            last_time = 0.0
            for node in nodes:
                if not node.is_word or not node.text:
                    continue
                t = node.start_time if node.start_time is not None else last_time
                last_time = t
                timed_entries.append((t, speaker, node.doc_index, node))

    timed_entries.sort(key=lambda item: (item[0], item[1], item[2]))
    return reconstruct_text_from_nodes([item[3] for item in timed_entries])


# ---------------------------------------------------------------------------
# Strict cross-speaker overlap filtering & optional same-speaker packing
# ---------------------------------------------------------------------------


def _intervals_overlap(
    start_a: float,
    end_a: float,
    start_b: float,
    end_b: float,
    tolerance_sec: float = 0.0,
) -> bool:
    """Return True iff `[start_a, end_a]` overlaps `[start_b, end_b]` by > tolerance_sec."""
    if tolerance_sec <= 0.0:
        return start_a < end_b and start_b < end_a
    overlap = min(end_a, end_b) - max(start_a, start_b)
    return overlap > tolerance_sec


def filter_non_overlapping_segments(
    segments: Sequence[AMISegment],
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 30.0,
    overlap_tolerance_sec: float = 0.0,
) -> tuple[list[AMISegment], dict[str, int]]:
    """Keep strictly non-overlapping, valid lexical segments within `[min, max]` duration.

    Cross-speaker overlap is tested against ALL timed segments from every other speaker
    in the same meeting (including non-lexical vocalizations and out-of-duration turns)
    so training audio never contains hidden overlapping voices.
    """
    stats = {
        "total_parsed": len(segments),
        "excluded_invalid_bounds": 0,
        "excluded_non_lexical": 0,
        "excluded_duration": 0,
        "excluded_overlap": 0,
        "kept": 0,
    }

    # Index all valid timed intervals per meeting for cross-speaker checks
    by_meeting: dict[str, list[AMISegment]] = {}
    for seg in segments:
        if seg.start_time >= 0.0 and seg.end_time > seg.start_time:
            by_meeting.setdefault(seg.meeting_id, []).append(seg)

    kept: list[AMISegment] = []
    for seg in segments:
        if seg.start_time < 0.0 or seg.end_time <= seg.start_time:
            stats["excluded_invalid_bounds"] += 1
            continue
        if not seg.has_lexical_text or not _has_lexical_content(seg.text):
            stats["excluded_non_lexical"] += 1
            continue
        duration = seg.duration
        if duration < min_duration_sec or duration > max_duration_sec:
            stats["excluded_duration"] += 1
            continue

        meeting_peers = by_meeting.get(seg.meeting_id, ())
        has_overlap = any(
            other.speaker != seg.speaker
            and _intervals_overlap(
                seg.start_time,
                seg.end_time,
                other.start_time,
                other.end_time,
                tolerance_sec=overlap_tolerance_sec,
            )
            for other in meeting_peers
        )
        if has_overlap:
            stats["excluded_overlap"] += 1
            continue

        kept.append(seg)

    kept.sort(key=lambda s: (s.meeting_id, s.start_time, s.end_time, s.speaker))
    stats["kept"] = len(kept)
    return kept, stats


def pack_same_speaker_segments(
    non_overlapping_segments: Sequence[AMISegment],
    all_meeting_segments: Sequence[AMISegment],
    max_gap_sec: float = 0.5,
    max_duration_sec: float = 20.0,
    overlap_tolerance_sec: float = 0.0,
) -> list[AMISegment]:
    """Merge adjacent same-speaker non-overlapping clips when no other speaker intervenes."""
    if not non_overlapping_segments:
        return []

    by_meeting_all: dict[str, list[AMISegment]] = {}
    for seg in all_meeting_segments:
        if seg.start_time >= 0.0 and seg.end_time > seg.start_time:
            by_meeting_all.setdefault(seg.meeting_id, []).append(seg)

    ordered = sorted(
        non_overlapping_segments,
        key=lambda s: (s.meeting_id, s.start_time, s.end_time, s.speaker),
    )

    packed: list[AMISegment] = [ordered[0]]
    for nxt in ordered[1:]:
        curr = packed[-1]
        same_turn_owner = (
            curr.meeting_id == nxt.meeting_id and curr.speaker == nxt.speaker
        )
        gap = nxt.start_time - curr.end_time
        merged_duration = nxt.end_time - curr.start_time

        can_merge = (
            same_turn_owner
            and 0.0 <= gap <= max_gap_sec
            and merged_duration <= max_duration_sec
        )
        if can_merge:
            other_speakers_overlap = any(
                other.speaker != curr.speaker
                and _intervals_overlap(
                    curr.start_time,
                    nxt.end_time,
                    other.start_time,
                    other.end_time,
                    tolerance_sec=overlap_tolerance_sec,
                )
                for other in by_meeting_all.get(curr.meeting_id, ())
            )
            if not other_speakers_overlap:
                packed[-1] = AMISegment(
                    meeting_id=curr.meeting_id,
                    speaker=curr.speaker,
                    segment_id=f"{curr.segment_id}+{nxt.segment_id}",
                    start_time=curr.start_time,
                    end_time=nxt.end_time,
                    text=f"{curr.text} {nxt.text}".strip(),
                    audio_path=curr.audio_path,
                    has_lexical_text=True,
                )
                continue

        packed.append(nxt)

    return packed


# ---------------------------------------------------------------------------
# Idempotent, resumable AMI downloader
# ---------------------------------------------------------------------------

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_THROTTLE_STATUS_CODES = frozenset({429, 503})
_DEFAULT_DOWNLOAD_HEADERS = {"User-Agent": "MeetingAI-AMI-Downloader/1.0"}
_CONTENT_RANGE_TOTAL_RE = re.compile(r"/(\d+)\s*$")


class _DownloadThrottler:
    """Coordinate polite request spacing and shared 429/503 cooldown across threads."""

    def __init__(self, min_interval_sec: float = 0.5) -> None:
        self._min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._next_allowed_at = 0.0

    def wait_turn(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait_for = max(0.0, self._next_allowed_at - now)
            start_at = max(now, self._next_allowed_at)
            self._next_allowed_at = start_at + self._min_interval_sec
        if wait_for > 0.0:
            time.sleep(wait_for)

    def backoff_until(self, delay_sec: float) -> None:
        if delay_sec <= 0.0:
            return
        with self._lock:
            target = time.monotonic() + float(delay_sec)
            if target > self._next_allowed_at:
                self._next_allowed_at = target


def _parse_retry_after(value: str | None) -> float | None:
    """Parse HTTP `Retry-After` header (seconds or HTTP-date) into delay seconds."""
    if not value:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _compute_retry_delay(
    attempt: int,
    status_code: int | None,
    retry_after: float | None,
    base_backoff_sec: float,
    max_backoff_sec: float,
) -> float:
    """Compute jittered exponential backoff, respecting `Retry-After` and 429/503 throttling."""
    if base_backoff_sec <= 0.0:
        delay = 0.0
    else:
        base = (
            max(base_backoff_sec * 2.0, 4.0)
            if status_code in _THROTTLE_STATUS_CODES
            else base_backoff_sec
        )
        jitter_cap = 2.0 if status_code in _THROTTLE_STATUS_CODES else 1.0
        delay = min(max_backoff_sec, base * (2 ** (attempt - 1))) + random.uniform(
            0.0, jitter_cap
        )
    if retry_after is not None:
        delay = max(delay, min(max(max_backoff_sec, 120.0), retry_after))
    return delay


def is_valid_wav_file(path: str | Path) -> bool:
    """Quickly validate a WAV file exists, is non-empty, and has a RIFF/WAVE header."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size <= 44:
        return False
    try:
        with p.open("rb") as fh:
            header = fh.read(12)
        return len(header) == 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except OSError:
        return False


def _download_file_resumable(
    url: str,
    dest_path: Path,
    timeout_sec: int = 60,
    max_retries: int = 8,
    chunk_bytes: int = 1024 * 1024,
    base_backoff_sec: float = 2.0,
    max_backoff_sec: float = 60.0,
    session: requests.Session | None = None,
    throttler: _DownloadThrottler | None = None,
) -> Path:
    """Download `url` to `dest_path` using `.part` staging, Range resume, and throttle-aware retries."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    owns_session = session is None
    active_session = requests.Session() if owns_session else session

    last_error: Exception | None = None
    try:
        for attempt in range(1, max_retries + 1):
            try:
                if throttler is not None:
                    throttler.wait_turn()

                existing_bytes = part_path.stat().st_size if part_path.exists() else 0
                headers = dict(_DEFAULT_DOWNLOAD_HEADERS)
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"

                with active_session.get(
                    url, headers=headers, stream=True, timeout=timeout_sec
                ) as resp:
                    if resp.status_code == 416 and existing_bytes > 0:
                        cr_match = _CONTENT_RANGE_TOTAL_RE.search(
                            resp.headers.get("Content-Range", "")
                        )
                        if cr_match and int(cr_match.group(1)) == existing_bytes:
                            part_path.replace(dest_path)
                            return dest_path
                        part_path.unlink(missing_ok=True)
                        raise OSError(
                            f"HTTP 416 for {url} with partial size {existing_bytes}; resetting .part file"
                        )

                    resp.raise_for_status()

                    if resp.status_code == 206 and existing_bytes > 0:
                        mode = "ab"
                    else:
                        mode = "wb"
                        existing_bytes = 0

                    bytes_written = 0
                    with part_path.open(mode) as fh:
                        for chunk in resp.iter_content(chunk_size=chunk_bytes):
                            if chunk:
                                fh.write(chunk)
                                bytes_written += len(chunk)

                    content_length_hdr = resp.headers.get("Content-Length")
                    if content_length_hdr and not resp.headers.get("Content-Encoding"):
                        try:
                            expected_len = int(content_length_hdr)
                        except ValueError:
                            expected_len = None
                        if expected_len is not None and bytes_written < expected_len:
                            raise OSError(
                                f"Incomplete download for {url}: received {bytes_written}/{expected_len} bytes"
                            )

                part_path.replace(dest_path)
                return dest_path
            except (requests.RequestException, OSError) as exc:
                last_error = exc
                status_code: int | None = None
                retry_after: float | None = None
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    status_code = int(exc.response.status_code)
                    retry_after = _parse_retry_after(
                        exc.response.headers.get("Retry-After")
                    )
                    if status_code not in _RETRYABLE_STATUS_CODES:
                        raise RuntimeError(
                            f"Failed to download {url} (HTTP {status_code})"
                        ) from exc

                if attempt < max_retries:
                    backoff = _compute_retry_delay(
                        attempt=attempt,
                        status_code=status_code,
                        retry_after=retry_after,
                        base_backoff_sec=base_backoff_sec,
                        max_backoff_sec=max_backoff_sec,
                    )
                    if throttler is not None and status_code in _THROTTLE_STATUS_CODES:
                        throttler.backoff_until(backoff)
                    logger.warning(
                        "Download attempt %d/%d failed for %s (%s). Retrying in %.1fs...",
                        attempt,
                        max_retries,
                        url,
                        exc,
                        backoff,
                    )
                    if backoff > 0.0:
                        time.sleep(backoff)
    finally:
        if owns_session:
            active_session.close()

    raise RuntimeError(
        f"Failed to download {url} after {max_retries} attempts"
    ) from last_error


def download_ami_audio(
    audio_dir: str | Path,
    ami_config: AMIConfig,
    meetings: Sequence[str] | None = None,
    max_workers: int = 2,
    force: bool = False,
    max_retries: int = 8,
    request_interval_sec: float = 0.5,
    recovery_cooldown_sec: float = 15.0,
) -> dict[str, str]:
    """Download AMI `.Mix-Headset.wav` files idempotently with throttle-aware retries."""
    dest_dir = Path(audio_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    target_meetings = (
        list(meetings) if meetings is not None else list(ami_config.splits.all_meetings)
    )
    base_url = ami_config.audio_base_url.rstrip("/") + "/"
    statuses: dict[str, str] = {}
    failed: dict[str, Exception] = {}

    throttler = _DownloadThrottler(min_interval_sec=request_interval_sec)
    thread_local = threading.local()
    created_sessions: list[requests.Session] = []
    sessions_lock = threading.Lock()

    def _get_thread_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            thread_local.session = sess
            with sessions_lock:
                created_sessions.append(sess)
        return sess

    def _fetch_one(
        meeting_id: str,
        active_throttler: _DownloadThrottler,
        session: requests.Session | None = None,
    ) -> tuple[str, str]:
        filename = f"{meeting_id}.Mix-Headset.wav"
        dest = dest_dir / filename
        if not force and is_valid_wav_file(dest):
            return meeting_id, "skipped"

        url = f"{base_url}{filename}"
        active_session = session if session is not None else _get_thread_session()
        _download_file_resumable(
            url,
            dest,
            max_retries=max_retries,
            session=active_session,
            throttler=active_throttler,
        )
        if not is_valid_wav_file(dest):
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file failed WAV header verification: {dest}")
        return meeting_id, "downloaded"

    try:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            future_map = {
                pool.submit(_fetch_one, mid, throttler): mid
                for mid in target_meetings
            }
            for future in as_completed(future_map):
                mid = future_map[future]
                try:
                    _, status = future.result()
                    statuses[mid] = status
                    logger.info("AMI audio %s: %s", mid, status)
                except Exception as exc:  # noqa: BLE001
                    failed[mid] = exc
                    logger.warning(
                        "Initial download pass failed for %s (%s); queuing for sequential recovery.",
                        mid,
                        exc,
                    )
    finally:
        for sess in created_sessions:
            sess.close()

    # Sequential cooldown recovery pass for any files throttled during concurrent fetching
    if failed:
        logger.warning(
            "%d/%d AMI audio downloads failed in initial pass (%s); waiting %.0fs before sequential recovery pass...",
            len(failed),
            len(target_meetings),
            ", ".join(sorted(failed)),
            recovery_cooldown_sec,
        )
        if recovery_cooldown_sec > 0.0:
            time.sleep(recovery_cooldown_sec)

        still_failed: dict[str, Exception] = {}
        recovery_throttler = _DownloadThrottler(
            min_interval_sec=max(request_interval_sec, 1.0)
            if request_interval_sec > 0.0
            else 0.0
        )
        with requests.Session() as recovery_session:
            for mid in sorted(failed):
                try:
                    _, status = _fetch_one(mid, recovery_throttler, recovery_session)
                    statuses[mid] = status
                    logger.info("AMI audio %s (recovery pass): %s", mid, status)
                except Exception as exc:  # noqa: BLE001
                    still_failed[mid] = exc
                    logger.error("Recovery download failed for %s: %s", mid, exc)

        if still_failed:
            missing_list = ", ".join(sorted(still_failed))
            raise RuntimeError(
                f"Failed to download {len(still_failed)}/{len(target_meetings)} AMI audio files "
                f"after recovery pass: [{missing_list}]"
            ) from next(iter(still_failed.values()))

    return statuses


def _annotations_present(annotations_dir: Path) -> bool:
    for subdir in _REQUIRED_ANNOTATION_DIRS:
        p = annotations_dir / subdir
        if not p.is_dir() or not any(p.iterdir()):
            return False
    return True


def extract_ami_annotations_zip(
    zip_path: str | Path,
    annotations_dir: str | Path,
) -> dict[str, int]:
    """Extract only `words/`, `segments/`, and `corpusResources/` safely from AMI ZIP."""
    dest_root = Path(annotations_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted_counts = {d: 0 for d in _REQUIRED_ANNOTATION_DIRS}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            matched_root: str | None = None
            rel_parts: tuple[str, ...] = ()
            for idx, part in enumerate(parts):
                if part in _REQUIRED_ANNOTATION_DIRS:
                    matched_root = part
                    rel_parts = parts[idx:]
                    break
            if matched_root is None:
                continue

            target_path = (dest_root.joinpath(*rel_parts)).resolve()
            if not str(target_path).startswith(str(dest_root)):
                raise ValueError(f"Unsafe ZIP member path detected: {member.filename}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target_path.open("wb") as dst:
                dst.write(src.read())
            extracted_counts[matched_root] += 1

    return extracted_counts


def download_ami_annotations(
    annotations_dir: str | Path,
    ami_config: AMIConfig,
    annotations_zip_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download and extract AMI manual annotations v1.6.2 idempotently."""
    dest_root = Path(annotations_dir)
    if not force and _annotations_present(dest_root):
        logger.info("AMI annotations already extracted at %s; skipping.", dest_root)
        return {"status": "skipped", "annotations_dir": str(dest_root)}

    if annotations_zip_path is not None:
        zip_file = Path(annotations_zip_path)
        if not zip_file.is_file():
            raise FileNotFoundError(f"Provided annotations ZIP not found: {zip_file}")
    else:
        zip_file = dest_root.parent / "ami_public_manual_1.6.2.zip"
        if force or not zip_file.is_file() or not zipfile.is_zipfile(zip_file):
            logger.info("Downloading AMI manual annotations from %s", ami_config.annotations_url)
            _download_file_resumable(ami_config.annotations_url, zip_file)
            if not zipfile.is_zipfile(zip_file):
                zip_file.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Downloaded AMI annotations archive failed ZIP verification: {zip_file}"
                )

    counts = extract_ami_annotations_zip(zip_file, dest_root)
    return {
        "status": "extracted",
        "annotations_dir": str(dest_root),
        "extracted_files": counts,
    }


# ---------------------------------------------------------------------------
# Manifest generation (44 train / 8 val / 8 test — test eval-only)
# ---------------------------------------------------------------------------


def _write_csv_manifest(records: Sequence[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "meeting_id",
        "speaker",
        "segment_id",
        "start_time",
        "end_time",
        "duration",
        "text",
        "audio_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in fieldnames})


def prepare_ami_manifests(
    audio_dir: str | Path,
    annotations_dir: str | Path,
    manifests_dir: str | Path,
    splits: AMISplitConfig,
    prep_config: DatasetPrepConfig,
    speakers: Sequence[str] = ("A", "B", "C", "D"),
) -> dict[str, Any]:
    """Generate `train.json`, `val.json`, `test.json` (eval-only), CSVs, and summary."""
    audio_root = Path(audio_dir)
    ann_root = Path(annotations_dir)
    out_root = Path(manifests_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "splits": splits.to_dict(),
        "prep_config": asdict(prep_config),
        "train": {},
        "val": {},
        "test": {},
    }

    # 1. Build Train (44) and Validation (8) fine-tuning manifests
    for split_name, meeting_ids in (
        ("train", splits.train_meetings),
        ("val", splits.val_meetings),
    ):
        split_clips: list[dict[str, Any]] = []
        agg_stats = {
            "meetings_processed": 0,
            "total_parsed": 0,
            "excluded_invalid_bounds": 0,
            "excluded_non_lexical": 0,
            "excluded_duration": 0,
            "excluded_overlap": 0,
            "kept_before_packing": 0,
            "kept_final": 0,
            "total_duration_sec": 0.0,
        }

        for meeting_id in meeting_ids:
            wav_path = audio_root / f"{meeting_id}.Mix-Headset.wav"
            all_segs = parse_meeting_annotations(
                meeting_id=meeting_id,
                annotations_dir=ann_root,
                speakers=speakers,
                audio_path=str(wav_path),
            )
            filtered, stats = filter_non_overlapping_segments(
                all_segs,
                min_duration_sec=prep_config.min_duration_sec,
                max_duration_sec=prep_config.max_duration_sec,
                overlap_tolerance_sec=prep_config.overlap_tolerance_sec,
            )

            agg_stats["meetings_processed"] += 1
            for key in (
                "total_parsed",
                "excluded_invalid_bounds",
                "excluded_non_lexical",
                "excluded_duration",
                "excluded_overlap",
            ):
                agg_stats[key] += stats[key]
            agg_stats["kept_before_packing"] += stats["kept"]

            final_segs = (
                pack_same_speaker_segments(
                    filtered,
                    all_meeting_segments=all_segs,
                    max_gap_sec=prep_config.pack_max_gap_sec,
                    max_duration_sec=prep_config.pack_max_duration_sec,
                    overlap_tolerance_sec=prep_config.overlap_tolerance_sec,
                )
                if prep_config.pack_same_speaker
                else filtered
            )

            agg_stats["kept_final"] += len(final_segs)
            agg_stats["total_duration_sec"] += sum(s.duration for s in final_segs)
            split_clips.extend(s.to_manifest_dict() for s in final_segs)

        agg_stats["total_duration_sec"] = round(agg_stats["total_duration_sec"], 2)
        agg_stats["total_duration_hours"] = round(
            agg_stats["total_duration_sec"] / 3600.0, 3
        )
        summary[split_name] = agg_stats

        json_payload = {
            "split": split_name,
            "usage": "training" if split_name == "train" else "validation",
            "meetings": list(meeting_ids),
            "stats": agg_stats,
            "clips": split_clips,
        }
        (out_root / f"{split_name}.json").write_text(
            json.dumps(json_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _write_csv_manifest(split_clips, out_root / f"{split_name}.csv")

    # 2. Build Test (8) manifest — strictly evaluation-only, never model input
    test_meetings_records: list[dict[str, Any]] = []
    for meeting_id in splits.test_meetings:
        wav_path = audio_root / f"{meeting_id}.Mix-Headset.wav"
        ref_segments = parse_meeting_annotations(
            meeting_id=meeting_id,
            annotations_dir=ann_root,
            speakers=speakers,
            audio_path=str(wav_path),
        )
        ref_text = build_meeting_reference_text(
            meeting_id=meeting_id,
            annotations_dir=ann_root,
            speakers=speakers,
        )
        test_meetings_records.append(
            {
                "meeting_id": meeting_id,
                "audio_path": str(wav_path),
                "split": "test",
                "usage": "evaluation_only",
                "reference_text": ref_text,
                "reference_segments": [s.to_manifest_dict() for s in ref_segments],
            }
        )

    test_payload = {
        "split": "test",
        "usage": "evaluation_only",
        "warning": "Test annotations are strictly for held-out evaluation, never model input.",
        "meetings": test_meetings_records,
    }
    (out_root / "test.json").write_text(
        json.dumps(test_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary["test"] = {
        "meetings_count": len(test_meetings_records),
        "total_reference_segments": sum(
            len(m["reference_segments"]) for m in test_meetings_records
        ),
        "usage": "evaluation_only",
    }

    (out_root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def run_prepare_pipeline(
    config: MeetingAIConfig,
    audio_dir: str | Path | None = None,
    annotations_dir: str | Path | None = None,
    manifests_dir: str | Path | None = None,
    download: bool = False,
    annotations_zip_path: str | Path | None = None,
    pack_same_speaker: bool | None = None,
    max_workers: int | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """End-to-end AMI dataset download (optional) and manifest build entry point."""
    resolved_audio = Path(audio_dir or config.paths.audio_dir)
    resolved_ann = Path(annotations_dir or config.paths.annotations_dir)
    resolved_manifests = Path(manifests_dir or config.paths.manifests_dir)

    prep_cfg = DatasetPrepConfig(
        min_duration_sec=config.dataset_prep.min_duration_sec,
        max_duration_sec=config.dataset_prep.max_duration_sec,
        overlap_tolerance_sec=config.dataset_prep.overlap_tolerance_sec,
        pack_same_speaker=(
            pack_same_speaker
            if pack_same_speaker is not None
            else config.dataset_prep.pack_same_speaker
        ),
        pack_max_gap_sec=config.dataset_prep.pack_max_gap_sec,
        pack_max_duration_sec=config.dataset_prep.pack_max_duration_sec,
        download_workers=(
            max_workers
            if max_workers is not None
            else config.dataset_prep.download_workers
        ),
    )

    result: dict[str, Any] = {}
    if download:
        result["audio_download"] = download_ami_audio(
            audio_dir=resolved_audio,
            ami_config=config.ami,
            max_workers=prep_cfg.download_workers,
            force=force_download,
        )
        result["annotations_download"] = download_ami_annotations(
            annotations_dir=resolved_ann,
            ami_config=config.ami,
            annotations_zip_path=annotations_zip_path,
            force=force_download,
        )

    result["manifests"] = prepare_ami_manifests(
        audio_dir=resolved_audio,
        annotations_dir=resolved_ann,
        manifests_dir=resolved_manifests,
        splits=config.ami.splits,
        prep_config=prep_cfg,
        speakers=config.ami.speakers,
    )
    return result
