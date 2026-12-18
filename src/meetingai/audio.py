"""Audio loading, mono 16 kHz resampling, safe normalization, and Librosa features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import librosa
import numpy as np
import soundfile as sf

from meetingai.config import AudioConfig
from meetingai.schemas import AudioFeatures, AudioSource, InvalidAudioError

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma"}
)
_SILENCE_PEAK_EPS = 1e-8


@dataclass
class LoadedAudio:
    """Validated, mono 16 kHz normalized audio preserving the original timeline."""

    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    original_sample_rate: int
    original_channels: int
    source_label: str
    is_silent: bool


def _to_mono(samples: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert 1D or 2D audio array to 1D float32 mono, returning `(mono, channels)`."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        raise InvalidAudioError("Audio signal is empty (0 samples).")
    if not np.all(np.isfinite(arr)):
        raise InvalidAudioError("Audio signal contains NaN or Inf values.")

    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32), 1

    if arr.ndim == 2:
        # Handle both (n_samples, n_channels) from soundfile/mic and (n_channels, n_samples)
        # from librosa/torch by treating the smaller dimension (<= 8) as channels.
        rows, cols = arr.shape
        if rows <= 8 and rows < cols:
            orig_channels = rows
            mono = np.mean(arr, axis=0, dtype=np.float32)
        else:
            orig_channels = cols
            mono = np.mean(arr, axis=1, dtype=np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32), int(orig_channels)

    raise InvalidAudioError(
        f"Expected 1D or 2D audio array, got shape {arr.shape}."
    )


def normalize_audio(samples: np.ndarray) -> tuple[np.ndarray, bool]:
    """Peak-normalize mono audio safely into [-1.0, 1.0] without NaN or div-by-zero.

    Returns:
        `(normalized_samples, is_silent)`
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        raise InvalidAudioError("Cannot normalize empty audio.")
    if not np.all(np.isfinite(arr)):
        raise InvalidAudioError("Cannot normalize audio containing NaN or Inf.")

    peak = float(np.max(np.abs(arr)))
    if peak <= _SILENCE_PEAK_EPS:
        return np.zeros_like(arr, dtype=np.float32), True

    return (arr / peak).astype(np.float32, copy=False), False


def _load_from_file(path: Path) -> tuple[np.ndarray, int, int]:
    if not path.exists():
        raise InvalidAudioError(f"Audio file does not exist: {path}")
    if not path.is_file():
        raise InvalidAudioError(f"Audio path is not a file: {path}")
    if path.stat().st_size == 0:
        raise InvalidAudioError(f"Audio file is empty (0 bytes): {path}")

    ext = path.suffix.lower()
    if ext and ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise InvalidAudioError(
            f"Unsupported audio format {ext!r}. Supported: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}"
        )

    # 1. Try soundfile (fast native decoder for WAV/FLAC/OGG and modern libsndfile MP3)
    sf_error: Exception | None = None
    try:
        data, orig_sr = sf.read(str(path), always_2d=True, dtype="float32")
        if orig_sr <= 0:
            raise InvalidAudioError(f"Invalid sample rate ({orig_sr}) in {path}")
        mono, orig_channels = _to_mono(data)
        return mono, int(orig_sr), orig_channels
    except InvalidAudioError:
        raise
    except Exception as exc:  # noqa: BLE001
        sf_error = exc

    # 2. Fallback to librosa (handles MP3 / container formats via audioread/ffmpeg)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data, orig_sr = librosa.load(str(path), sr=None, mono=False)
        if orig_sr is None or orig_sr <= 0:
            raise InvalidAudioError(f"Invalid sample rate ({orig_sr}) in {path}")
        mono, orig_channels = _to_mono(data)
        return mono, int(orig_sr), orig_channels
    except InvalidAudioError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InvalidAudioError(
            f"Could not decode audio file '{path.name}': soundfile failed ({sf_error}); "
            f"librosa fallback failed ({exc})."
        ) from exc


def load_audio(
    audio_source: AudioSource,
    config: AudioConfig | None = None,
) -> LoadedAudio:
    """Load WAV/MP3 path or `(samples, sample_rate)` tuple to mono 16 kHz float32."""
    cfg = config or AudioConfig()

    if isinstance(audio_source, tuple):
        if len(audio_source) != 2:
            raise InvalidAudioError(
                "Tuple audio_source must be (samples, sample_rate)."
            )
        raw_samples, raw_sr = audio_source
        try:
            orig_sr = int(raw_sr)
        except (TypeError, ValueError) as exc:
            raise InvalidAudioError(f"Invalid sample rate: {raw_sr!r}") from exc
        if orig_sr <= 0:
            raise InvalidAudioError(f"Sample rate must be positive, got {orig_sr}.")
        mono, orig_channels = _to_mono(raw_samples)
        source_label = "microphone"
    elif isinstance(audio_source, (str, Path)):
        path = Path(audio_source)
        mono, orig_sr, orig_channels = _load_from_file(path)
        source_label = path.name
    else:
        raise InvalidAudioError(
            f"Unsupported audio_source type: {type(audio_source).__name__}. "
            "Expected str, Path, or (samples, sample_rate) tuple."
        )

    target_sr = int(cfg.target_sr)
    if orig_sr != target_sr:
        mono = librosa.resample(
            mono,
            orig_sr=orig_sr,
            target_sr=target_sr,
        ).astype(np.float32, copy=False)

    if mono.size == 0:
        raise InvalidAudioError("Resampled audio contains 0 samples.")

    if cfg.normalize:
        normalized, is_silent = normalize_audio(mono)
    else:
        is_silent = float(np.max(np.abs(mono))) <= _SILENCE_PEAK_EPS
        normalized = mono.astype(np.float32, copy=False)

    duration_sec = float(normalized.size) / float(target_sr)
    return LoadedAudio(
        samples=normalized,
        sample_rate=target_sr,
        duration_sec=duration_sec,
        original_sample_rate=orig_sr,
        original_channels=orig_channels,
        source_label=source_label,
        is_silent=is_silent,
    )


def _downsample_waveform_preview(
    samples: np.ndarray,
    sample_rate: int,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample waveform while preserving peak excursions for crisp GUI plots."""
    n = samples.size
    if n <= max_points or max_points <= 0:
        times = np.arange(n, dtype=np.float32) / float(sample_rate)
        return samples.astype(np.float32, copy=True), times

    # Split into `max_points` bins and select the sample with largest magnitude per bin
    edges = np.linspace(0, n, num=max_points + 1, dtype=np.int64)
    preview = np.empty(max_points, dtype=np.float32)
    times = np.empty(max_points, dtype=np.float32)
    for i in range(max_points):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            lo = min(lo, n - 1)
            preview[i] = samples[lo]
            times[i] = lo / float(sample_rate)
        else:
            segment = samples[lo:hi]
            local_idx = int(np.argmax(np.abs(segment)))
            sample_idx = lo + local_idx
            preview[i] = segment[local_idx]
            times[i] = sample_idx / float(sample_rate)
    return preview, times


def extract_audio_features(
    samples: np.ndarray,
    sample_rate: int = 16000,
    config: AudioConfig | None = None,
    frame_energies: np.ndarray | None = None,
    frame_times: np.ndarray | None = None,
    vad_threshold_used: float = 0.0,
) -> AudioFeatures:
    """Compute visualization-ready waveform preview, log-power spectrogram, and MFCCs."""
    cfg = config or AudioConfig()
    y = np.asarray(samples, dtype=np.float32)
    if y.ndim != 1 or y.size == 0:
        raise InvalidAudioError("extract_audio_features expects a non-empty 1D signal.")

    duration_sec = float(y.size) / float(sample_rate)
    waveform_preview, waveform_times = _downsample_waveform_preview(
        y, sample_rate=sample_rate, max_points=cfg.waveform_preview_points
    )

    n_fft = int(cfg.n_fft)
    y_pad = np.pad(y, (0, n_fft - y.size), mode="constant") if y.size < n_fft else y
    hop_length = min(int(cfg.hop_length), n_fft)

    stft = librosa.stft(y_pad, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    max_mag = float(np.max(magnitude)) if magnitude.size > 0 else 0.0
    ref_val = max_mag if max_mag > 1e-10 else 1.0
    spectrogram_db = librosa.amplitude_to_db(
        magnitude, ref=ref_val, amin=1e-10
    ).astype(np.float32)
    spectrogram_freqs = librosa.fft_frequencies(
        sr=sample_rate, n_fft=n_fft
    ).astype(np.float32)
    spectrogram_times = librosa.frames_to_time(
        np.arange(spectrogram_db.shape[1]), sr=sample_rate, hop_length=hop_length
    ).astype(np.float32)

    mfcc = librosa.feature.mfcc(
        y=y_pad,
        sr=sample_rate,
        n_mfcc=cfg.n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=cfg.n_mels,
    ).astype(np.float32)
    mfcc_times = librosa.frames_to_time(
        np.arange(mfcc.shape[1]), sr=sample_rate, hop_length=hop_length
    ).astype(np.float32)

    if frame_energies is None or frame_times is None:
        rms = librosa.feature.rms(
            y=y_pad, frame_length=n_fft, hop_length=hop_length, center=False
        )[0].astype(np.float32)
        f_times = librosa.frames_to_time(
            np.arange(rms.size), sr=sample_rate, hop_length=hop_length
        ).astype(np.float32)
        frame_energies = rms
        frame_times = f_times
    else:
        frame_energies = np.asarray(frame_energies, dtype=np.float32)
        frame_times = np.asarray(frame_times, dtype=np.float32)

    return AudioFeatures(
        sample_rate=int(sample_rate),
        duration_sec=duration_sec,
        waveform_preview=waveform_preview,
        waveform_times=waveform_times,
        spectrogram_db=spectrogram_db,
        spectrogram_freqs=spectrogram_freqs,
        spectrogram_times=spectrogram_times,
        mfcc=mfcc,
        mfcc_times=mfcc_times,
        frame_energies=frame_energies,
        frame_times=frame_times,
        vad_threshold_used=float(vad_threshold_used),
    )
