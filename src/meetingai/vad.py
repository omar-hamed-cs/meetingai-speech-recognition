"""Configurable short-frame energy-based VAD, interval merging, and <=30s splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from meetingai.schemas import TimeSegment, VADConfig

_SILENCE_RMS_EPS = 1e-8


@dataclass
class VADResult:
    """Output of energy-based VAD with exact meeting-timeline timestamps."""

    segments: list[TimeSegment]
    raw_segments: list[TimeSegment]
    frame_energies: np.ndarray
    frame_times: np.ndarray
    threshold_used: float


def compute_frame_rms(
    samples: np.ndarray,
    sample_rate: int = 16000,
    frame_length_ms: float = 25.0,
    hop_length_ms: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute short-frame RMS energy and frame center timestamps in seconds."""
    y = np.asarray(samples, dtype=np.float32)
    if y.ndim != 1 or y.size == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    frame_len = max(1, int(round(sample_rate * frame_length_ms / 1000.0)))
    hop_len = max(1, int(round(sample_rate * hop_length_ms / 1000.0)))

    if y.size < frame_len:
        padded = np.pad(y, (0, frame_len - y.size), mode="constant")
        rms = np.array([float(np.sqrt(np.mean(padded * padded)))], dtype=np.float32)
        times = np.array([0.5 * y.size / float(sample_rate)], dtype=np.float32)
        return rms, times

    n_frames = 1 + (y.size - frame_len) // hop_len
    stride = y.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, frame_len),
        strides=(hop_len * stride, stride),
    )
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)).astype(np.float32)
    frame_starts = np.arange(n_frames, dtype=np.float64) * hop_len
    frame_centers = (frame_starts + 0.5 * frame_len) / float(sample_rate)
    return rms, frame_centers.astype(np.float32)


def compute_energy_threshold(
    frame_energies: np.ndarray,
    config: VADConfig,
) -> float:
    """Resolve the active energy threshold in either `fixed` or `adaptive` mode."""
    if config.threshold_mode == "fixed":
        return float(config.energy_threshold)

    if frame_energies.size == 0:
        return max(float(config.adaptive_min_floor), 1e-4)

    peak = float(np.max(frame_energies))
    if peak <= _SILENCE_RMS_EPS:
        return max(float(config.adaptive_min_floor), 1e-4)

    noise_floor = float(np.percentile(frame_energies, config.adaptive_percentile))
    # Cap adaptive threshold relative to peak so continuous-speech clips without
    # leading/trailing silence are not misclassified as silence, while keeping
    # adaptive_min_floor active to reject pure low-level silence/noise.
    adaptive_val = min(noise_floor * config.adaptive_multiplier, 0.35 * peak)
    return float(max(config.adaptive_min_floor, adaptive_val))


def _merge_segments(
    segments: list[TimeSegment],
    max_gap_sec: float,
) -> list[TimeSegment]:
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    merged: list[TimeSegment] = [ordered[0]]
    for seg in ordered[1:]:
        prev = merged[-1]
        if seg.start - prev.end <= max_gap_sec + 1e-9:
            merged[-1] = TimeSegment(start=prev.start, end=max(prev.end, seg.end))
        else:
            merged.append(seg)
    return merged


def _split_long_segment(
    segment: TimeSegment,
    frame_energies: np.ndarray,
    frame_times: np.ndarray,
    threshold_used: float,
    config: VADConfig,
) -> list[TimeSegment]:
    """Split a >max_chunk_sec interval at lowest-energy valleys inside [22s, 29.5s]."""
    max_len = float(config.max_chunk_sec)
    if segment.duration <= max_len + 1e-6:
        return [segment]

    chunks: list[TimeSegment] = []
    cursor = float(segment.start)
    end = float(segment.end)
    search_end_offset = min(29.5, max(config.split_search_start_sec + 0.5, max_len - 0.5))

    # Median energy inside this speech interval for quiet-valley detection
    seg_mask = (frame_times >= segment.start) & (frame_times <= segment.end)
    seg_median_energy = (
        float(np.median(frame_energies[seg_mask]))
        if np.any(seg_mask)
        else threshold_used
    )
    quiet_valley_cutoff = max(threshold_used * 1.25, 0.35 * seg_median_energy)

    while end - cursor > max_len + 1e-6:
        win_start = cursor + float(config.split_search_start_sec)
        win_end = min(end, cursor + search_end_offset)

        idx = np.where((frame_times >= win_start) & (frame_times <= win_end))[0]
        if idx.size > 0:
            local_min_pos = int(np.argmin(frame_energies[idx]))
            valley_idx = int(idx[local_min_pos])
            split_t = float(frame_times[valley_idx])
            valley_energy = float(frame_energies[valley_idx])
            # Guarantee strict progress and chunk <= max_len
            split_t = min(cursor + max_len, max(cursor + 1.0, split_t))
            is_quiet_valley = valley_energy <= quiet_valley_cutoff
        else:
            split_t = cursor + max_len
            is_quiet_valley = False

        chunks.append(TimeSegment(start=cursor, end=split_t))

        if is_quiet_valley:
            cursor = split_t
        else:
            # Forced split inside active speech: retain small overlap so boundary words aren't clipped
            next_cursor = split_t - float(config.forced_split_overlap_sec)
            cursor = max(cursor + 1.0, next_cursor)

    if end - cursor > 1e-4:
        chunks.append(TimeSegment(start=cursor, end=end))

    return chunks


def detect_speech_segments_from_energies(
    frame_energies: np.ndarray,
    frame_times: np.ndarray,
    total_duration: float,
    config: VADConfig | None = None,
) -> VADResult:
    """Run threshold, merging, and <=30s splitting on precomputed short-frame RMS energies."""
    cfg = config or VADConfig()
    threshold_used = compute_energy_threshold(frame_energies, cfg)

    if frame_energies.size == 0 or total_duration <= 0.0:
        return VADResult(
            segments=[],
            raw_segments=[],
            frame_energies=frame_energies,
            frame_times=frame_times,
            threshold_used=threshold_used,
        )

    active = frame_energies > threshold_used
    if not np.any(active):
        return VADResult(
            segments=[],
            raw_segments=[],
            frame_energies=frame_energies,
            frame_times=frame_times,
            threshold_used=threshold_used,
        )

    frame_len_sec = cfg.frame_length_ms / 1000.0
    hop_len_sec = cfg.hop_length_ms / 1000.0
    min_click_sec = min(0.05, cfg.min_speech_sec)

    # Extract contiguous active frame runs
    padded_mask = np.concatenate(([False], active, [False]))
    diff = np.diff(padded_mask.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    bursts: list[TimeSegment] = []
    for s_idx, e_idx in zip(starts, ends):
        seg_start = float(s_idx) * hop_len_sec
        seg_end = min(total_duration, float(e_idx - 1) * hop_len_sec + frame_len_sec)
        if seg_end - seg_start >= min_click_sec:
            bursts.append(TimeSegment(start=seg_start, end=seg_end))

    # Merge nearby bursts, then discard intervals shorter than min_speech_sec
    merged = _merge_segments(bursts, max_gap_sec=cfg.merge_gap_sec)
    merged = [seg for seg in merged if seg.duration >= cfg.min_speech_sec]

    # Apply pre/post hangover padding and re-merge any newly touching intervals
    padded_segs = [
        TimeSegment(
            start=max(0.0, seg.start - cfg.hangover_sec),
            end=min(total_duration, seg.end + cfg.hangover_sec),
        )
        for seg in merged
    ]
    raw_segments = _merge_segments(padded_segs, max_gap_sec=0.0)

    # Split intervals > max_chunk_sec at minimum-energy valleys while retaining meeting timestamps
    final_chunks: list[TimeSegment] = []
    for seg in raw_segments:
        final_chunks.extend(
            _split_long_segment(
                segment=seg,
                frame_energies=frame_energies,
                frame_times=frame_times,
                threshold_used=threshold_used,
                config=cfg,
            )
        )

    return VADResult(
        segments=final_chunks,
        raw_segments=raw_segments,
        frame_energies=frame_energies,
        frame_times=frame_times,
        threshold_used=threshold_used,
    )


def detect_speech_segments(
    samples: np.ndarray,
    sample_rate: int = 16000,
    config: VADConfig | None = None,
) -> VADResult:
    """Run short-frame energy VAD, merge nearby intervals, and split >30s chunks."""
    cfg = config or VADConfig()
    y = np.asarray(samples, dtype=np.float32)
    total_duration = float(y.size) / float(sample_rate) if y.size > 0 else 0.0

    frame_energies, frame_times = compute_frame_rms(
        y,
        sample_rate=sample_rate,
        frame_length_ms=cfg.frame_length_ms,
        hop_length_ms=cfg.hop_length_ms,
    )
    return detect_speech_segments_from_energies(
        frame_energies=frame_energies,
        frame_times=frame_times,
        total_duration=total_duration,
        config=cfg,
    )
