"""Speaker diarization using frozen ECAPA-TDNN embeddings and scikit-learn K-Means."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import inspect
import logging
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
from sklearn.cluster import KMeans

from meetingai.config import DiarizationConfig
from meetingai.schemas import SpeakerTurn, TimeSegment

logger = logging.getLogger(__name__)


@dataclass
class DiarizationResult:
    """Output of speaker diarization."""

    turns: list[SpeakerTurn]
    num_speakers_found: int
    warnings: list[str]


class SpeakerEmbedder(Protocol):
    """Protocol for ECAPA-TDNN or offline test-double speaker embedders."""

    def embed_batch(
        self,
        waveforms: Sequence[np.ndarray],
        sample_rate: int = 16000,
    ) -> np.ndarray: ...


def _apply_speechbrain_compat_shims() -> None:
    """Apply runtime compatibility shims for SpeechBrain 1.0 on newer torchaudio/hf_hub.

    1. `torchaudio >= 2.9` removed `torchaudio.list_audio_backends()`, which SpeechBrain
       checks on import.
    2. Newer `huggingface_hub` removed `use_auth_token` from `hf_hub_download()`, which
       SpeechBrain 1.0's fetching utilities may still pass as a keyword argument.
    """
    try:
        import torchaudio

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]
        if not hasattr(torchaudio, "get_audio_backend"):
            torchaudio.get_audio_backend = lambda: "soundfile"  # type: ignore[attr-defined]
    except ImportError:
        pass

    try:
        import huggingface_hub

        orig_download = huggingface_hub.hf_hub_download
        sig = inspect.signature(orig_download)
        if "use_auth_token" not in sig.parameters and not getattr(
            orig_download, "_meetingai_shimmed", False
        ):
            def _shimmed_hf_hub_download(*args: Any, **kwargs: Any) -> Any:
                if "use_auth_token" in kwargs:
                    token_val = kwargs.pop("use_auth_token")
                    if "token" not in kwargs and token_val is not None:
                        kwargs["token"] = token_val
                return orig_download(*args, **kwargs)

            _shimmed_hf_hub_download._meetingai_shimmed = True  # type: ignore[attr-defined]
            huggingface_hub.hf_hub_download = _shimmed_hf_hub_download
    except ImportError:
        pass


class ECAPAEmbedder:
    """Lazy-loaded frozen `speechbrain/spkrec-ecapa-voxceleb` embedding extractor."""

    def __init__(
        self,
        model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
        savedir: str | Path = "pretrained_models/spkrec-ecapa-voxceleb",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.savedir = str(savedir)
        self._requested_device = device
        self._classifier: Any = None
        self._device: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._classifier is not None

    def load(self) -> None:
        if self.is_loaded:
            return

        _apply_speechbrain_compat_shims()
        import torch

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier  # type: ignore[no-redef]

        if self._requested_device:
            device = self._requested_device
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            # Keep ECAPA on CPU when CUDA isn't available (SpeechBrain ops can hit MPS gaps)
            device = "cpu"

        logger.info("Loading frozen ECAPA-TDNN '%s' on %s...", self.model_id, device)
        self._classifier = EncoderClassifier.from_hparams(
            source=self.model_id,
            savedir=self.savedir,
            run_opts={"device": device},
        )
        self._classifier.eval()
        for param in self._classifier.parameters():
            param.requires_grad_(False)
        self._device = device

    def embed_batch(
        self,
        waveforms: Sequence[np.ndarray],
        sample_rate: int = 16000,
    ) -> np.ndarray:
        """Extract frozen L2-unnormalized ECAPA embeddings `(N, D)` for speech windows."""
        if not waveforms:
            return np.zeros((0, 0), dtype=np.float32)

        self.load()
        import torch

        batch_size = 32 if self._device == "cuda" else 8
        all_embs: list[np.ndarray] = []

        for i in range(0, len(waveforms), batch_size):
            batch = waveforms[i : i + batch_size]
            lengths = [max(1, int(w.size)) for w in batch]
            max_len = max(lengths)
            padded = np.zeros((len(batch), max_len), dtype=np.float32)
            for row, w in enumerate(batch):
                if w.size > 0:
                    padded[row, : w.size] = w

            wav_tensor = torch.from_numpy(padded).to(self._device)
            wav_lens = torch.tensor(
                [length / float(max_len) for length in lengths],
                dtype=torch.float32,
                device=self._device,
            )
            with torch.no_grad():
                emb = self._classifier.encode_batch(wav_tensor, wav_lens=wav_lens)
                emb_np = emb.squeeze(1).detach().cpu().numpy().astype(np.float32)
                if emb_np.ndim == 1:
                    emb_np = emb_np[np.newaxis, :]
                all_embs.append(emb_np)

        return np.vstack(all_embs)


def extract_speech_windows(
    samples: np.ndarray,
    sample_rate: int,
    vad_segments: Sequence[TimeSegment],
    config: DiarizationConfig | None = None,
) -> tuple[list[TimeSegment], list[np.ndarray]]:
    """Slice speech-only sliding windows (e.g. 1.5s win / 0.5s hop) inside VAD regions."""
    cfg = config or DiarizationConfig()
    win_sec = float(cfg.window_sec)
    hop_sec = float(cfg.hop_sec)
    min_sec = float(cfg.min_window_sec)
    total_dur = float(samples.size) / float(sample_rate) if samples.size > 0 else 0.0

    window_spans: list[TimeSegment] = []
    short_fallbacks: list[TimeSegment] = []

    for seg in sorted(vad_segments, key=lambda s: (s.start, s.end)):
        s_start = max(0.0, seg.start)
        s_end = min(total_dur, seg.end)
        dur = s_end - s_start
        if dur <= 1e-4:
            continue
        if dur < min_sec:
            short_fallbacks.append(TimeSegment(start=s_start, end=s_end))
            continue
        if dur <= win_sec + 1e-6:
            window_spans.append(TimeSegment(start=s_start, end=s_end))
            continue

        cursor = s_start
        last_end = s_start
        while cursor + win_sec <= s_end + 1e-6:
            w_end = min(s_end, cursor + win_sec)
            window_spans.append(TimeSegment(start=cursor, end=w_end))
            last_end = w_end
            cursor += hop_sec

        # Cover trailing tail if more than 25% of a window remains uncovered
        if s_end - last_end > 0.25 * win_sec:
            tail_start = max(s_start, s_end - win_sec)
            if not window_spans or tail_start > window_spans[-1].start + 1e-3:
                window_spans.append(TimeSegment(start=tail_start, end=s_end))

    if not window_spans and short_fallbacks:
        window_spans = short_fallbacks

    min_samples = max(1, int(round(min_sec * sample_rate)))
    waveforms: list[np.ndarray] = []
    valid_spans: list[TimeSegment] = []
    for span in window_spans:
        i0 = max(0, int(round(span.start * sample_rate)))
        i1 = min(samples.size, int(round(span.end * sample_rate)))
        if i1 <= i0:
            continue
        chunk = np.ascontiguousarray(samples[i0:i1], dtype=np.float32)
        if chunk.size < min_samples:
            chunk = np.pad(chunk, (0, min_samples - chunk.size), mode="constant")
        valid_spans.append(span)
        waveforms.append(chunk)

    return valid_spans, waveforms


def preprocess_embeddings(
    embeddings: np.ndarray,
    mean_center: bool = True,
    l2_normalize: bool = True,
) -> np.ndarray:
    """Apply meeting-mean centering and L2 normalization before K-Means clustering."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr

    out = arr.copy()
    if mean_center and out.shape[0] > 1:
        out = out - np.mean(out, axis=0, keepdims=True)
    if l2_normalize:
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = out / np.maximum(norms, 1e-12)
    return out


def cluster_embeddings(
    embeddings: np.ndarray,
    num_speakers: int,
    config: DiarizationConfig | None = None,
) -> tuple[np.ndarray, int, list[str]]:
    """Cluster normalized speaker embeddings with scikit-learn K-Means (`k` in 2..4)."""
    cfg = config or DiarizationConfig()
    warnings_list: list[str] = []

    n_samples = int(embeddings.shape[0]) if embeddings.ndim == 2 else 0
    if n_samples == 0:
        return (
            np.zeros(0, dtype=np.int32),
            0,
            ["No voiced windows available for speaker clustering."],
        )

    effective_k = min(int(num_speakers), n_samples)
    if effective_k < int(num_speakers):
        warnings_list.append(
            f"Audio contained only {n_samples} voiced window(s); reduced speaker clusters "
            f"from {num_speakers} to {effective_k}."
        )

    processed = preprocess_embeddings(
        embeddings,
        mean_center=cfg.mean_center,
        l2_normalize=cfg.l2_normalize,
    )

    if effective_k <= 1:
        return np.zeros(n_samples, dtype=np.int32), 1, warnings_list

    # Guard against degenerate identical embeddings
    if float(np.max(np.std(processed, axis=0))) < 1e-7:
        warnings_list.append(
            "Speaker embeddings had near-zero variance; assigned all windows to Speaker 1."
        )
        return np.zeros(n_samples, dtype=np.int32), 1, warnings_list

    kmeans = KMeans(
        n_clusters=effective_k,
        init="k-means++",
        n_init=cfg.kmeans_n_init,
        random_state=cfg.kmeans_random_state,
    )
    labels = kmeans.fit_predict(processed).astype(np.int32)
    unique_found = int(len(np.unique(labels)))
    return labels, unique_found, warnings_list


def _majority_smooth(labels: list[int], window_frames: int) -> list[int]:
    """Mode-filter a contiguous label sequence over an odd window size."""
    n = len(labels)
    if window_frames <= 1 or n <= 2:
        return list(labels)
    half = window_frames // 2
    smoothed: list[int] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        counts = Counter(labels[lo:hi])
        # Break ties by preferring the current frame's own label
        best_count = max(counts.values())
        if counts[labels[i]] == best_count:
            smoothed.append(labels[i])
        else:
            smoothed.append(counts.most_common(1)[0][0])
    return smoothed


def windows_to_speaker_turns(
    windows: Sequence[TimeSegment],
    labels: Sequence[int],
    config: DiarizationConfig | None = None,
    grid_step_sec: float = 0.1,
) -> list[SpeakerTurn]:
    """Aggregate overlapping window votes on a fine timeline, smooth, and merge turns."""
    cfg = config or DiarizationConfig()
    if not windows or len(windows) != len(labels):
        return []

    max_end = max(w.end for w in windows)
    n_bins = max(1, int(np.ceil(max_end / grid_step_sec)))
    votes: list[list[int]] = [[] for _ in range(n_bins)]

    for span, label in zip(windows, labels):
        b0 = max(0, int(np.floor(span.start / grid_step_sec)))
        b1 = min(n_bins, int(np.ceil(span.end / grid_step_sec)))
        if b1 <= b0:
            b1 = min(n_bins, b0 + 1)
        for b in range(b0, b1):
            votes[b].append(int(label))

    # Resolve majority vote per voiced bin (-1 for unvoiced bins)
    bin_labels = [-1] * n_bins
    for b, bin_votes in enumerate(votes):
        if bin_votes:
            bin_labels[b] = Counter(bin_votes).most_common(1)[0][0]

    # Smooth contiguous voiced runs independently
    idx = 0
    while idx < n_bins:
        if bin_labels[idx] == -1:
            idx += 1
            continue
        run_end = idx
        while run_end < n_bins and bin_labels[run_end] != -1:
            run_end += 1
        smoothed = _majority_smooth(
            bin_labels[idx:run_end], window_frames=cfg.smooth_window_frames
        )
        bin_labels[idx:run_end] = smoothed
        idx = run_end

    # Convert contiguous bin runs into raw (cluster_id, start, end) intervals
    raw_turns: list[tuple[int, float, float]] = []
    idx = 0
    while idx < n_bins:
        cid = bin_labels[idx]
        if cid == -1:
            idx += 1
            continue
        run_end = idx + 1
        while run_end < n_bins and bin_labels[run_end] == cid:
            run_end += 1
        t_start = round(idx * grid_step_sec, 4)
        t_end = round(min(max_end, run_end * grid_step_sec), 4)
        if t_end > t_start:
            raw_turns.append((cid, t_start, t_end))
        idx = run_end

    if not raw_turns:
        return []

    # Suppress isolated short flickers sandwiched between identical speaker turns
    if len(raw_turns) >= 3 and cfg.min_turn_sec > 0.0:
        filtered: list[tuple[int, float, float]] = list(raw_turns)
        changed = True
        while changed and len(filtered) >= 3:
            changed = False
            next_list: list[tuple[int, float, float]] = [filtered[0]]
            i = 1
            while i < len(filtered) - 1:
                prev_c, prev_s, prev_e = next_list[-1]
                cur_c, cur_s, cur_e = filtered[i]
                nxt_c, nxt_s, nxt_e = filtered[i + 1]
                if (
                    prev_c == nxt_c
                    and cur_c != prev_c
                    and (cur_e - cur_s) < cfg.min_turn_sec
                    and (cur_s - prev_e) <= cfg.merge_gap_sec
                    and (nxt_s - cur_e) <= cfg.merge_gap_sec
                ):
                    next_list[-1] = (prev_c, prev_s, nxt_e)
                    i += 2
                    changed = True
                else:
                    next_list.append((cur_c, cur_s, cur_e))
                    i += 1
            if i == len(filtered) - 1:
                next_list.append(filtered[-1])
            filtered = next_list
        raw_turns = filtered

    # Merge adjacent same-speaker turns within merge_gap_sec
    merged: list[tuple[int, float, float]] = [raw_turns[0]]
    for cid, t_start, t_end in raw_turns[1:]:
        prev_c, prev_s, prev_e = merged[-1]
        if cid == prev_c and (t_start - prev_e) <= cfg.merge_gap_sec + 1e-6:
            merged[-1] = (prev_c, prev_s, max(prev_e, t_end))
        else:
            merged.append((cid, t_start, t_end))

    # Assign deterministic anonymous labels ("Speaker 1" .. "Speaker k") by first appearance
    cluster_to_name: dict[int, str] = {}
    turns: list[SpeakerTurn] = []
    for cid, t_start, t_end in merged:
        if cid not in cluster_to_name:
            cluster_to_name[cid] = f"Speaker {len(cluster_to_name) + 1}"
        turns.append(
            SpeakerTurn(
                speaker=cluster_to_name[cid],
                start=t_start,
                end=t_end,
            )
        )
    return turns


class SpeakerDiarizer:
    """End-to-end speaker diarization orchestrating ECAPA-TDNN + K-Means + turn merging."""

    def __init__(
        self,
        config: DiarizationConfig | None = None,
        embedder: SpeakerEmbedder | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or DiarizationConfig()
        self.embedder: SpeakerEmbedder = embedder or ECAPAEmbedder(
            model_id=self.config.model_id,
            device=device,
        )

    def diarize(
        self,
        samples: np.ndarray,
        sample_rate: int,
        vad_segments: Sequence[TimeSegment],
        num_speakers: int,
    ) -> DiarizationResult:
        """Produce merged anonymous speaker turns (`Speaker 1..k`) inside VAD regions."""
        if not vad_segments:
            return DiarizationResult(turns=[], num_speakers_found=0, warnings=[])

        windows, waveforms = extract_speech_windows(
            samples=samples,
            sample_rate=sample_rate,
            vad_segments=vad_segments,
            config=self.config,
        )
        if not windows:
            return DiarizationResult(
                turns=[],
                num_speakers_found=0,
                warnings=["No voiced windows long enough for speaker diarization."],
            )

        embeddings = self.embedder.embed_batch(waveforms, sample_rate=sample_rate)
        labels, num_found, warnings_list = cluster_embeddings(
            embeddings=embeddings,
            num_speakers=num_speakers,
            config=self.config,
        )
        turns = windows_to_speaker_turns(
            windows=windows,
            labels=labels,
            config=self.config,
        )
        unique_turn_speakers = len({t.speaker for t in turns})
        return DiarizationResult(
            turns=turns,
            num_speakers_found=unique_turn_speakers if unique_turn_speakers > 0 else num_found,
            warnings=warnings_list,
        )
