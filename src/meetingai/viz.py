"""Optional headless-safe Matplotlib plotting helpers for AudioFeatures."""

from __future__ import annotations

from typing import Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from meetingai.schemas import AudioFeatures, SpeakerTurn, TimeSegment

_SPEAKER_PALETTE = ("#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2", "#dc2626")


def _new_figure(figsize: tuple[float, float], dpi: int = 100) -> Figure:
    """Create a thread-safe, headless-safe Matplotlib Figure without global pyplot state."""
    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


def plot_waveform(
    features: AudioFeatures,
    vad_segments: Sequence[TimeSegment] | None = None,
    speaker_turns: Sequence[SpeakerTurn] | None = None,
    title: str = "Waveform",
    figsize: tuple[float, float] = (10.0, 3.0),
) -> Figure:
    """Plot downsampled mono waveform with optional VAD or speaker-turn shading."""
    fig = _new_figure(figsize)
    ax = fig.add_subplot(1, 1, 1)

    ax.plot(
        features.waveform_times,
        features.waveform_preview,
        color="#1f2937",
        linewidth=0.7,
        label="Amplitude",
    )

    if speaker_turns:
        speaker_colors: dict[str, str] = {}
        seen_labels: set[str] = set()
        for turn in speaker_turns:
            if turn.speaker not in speaker_colors:
                color = _SPEAKER_PALETTE[len(speaker_colors) % len(_SPEAKER_PALETTE)]
                speaker_colors[turn.speaker] = color
            label = turn.speaker if turn.speaker not in seen_labels else None
            seen_labels.add(turn.speaker)
            ax.axvspan(
                turn.start,
                turn.end,
                alpha=0.18,
                color=speaker_colors[turn.speaker],
                label=label,
            )
    elif vad_segments:
        for idx, seg in enumerate(vad_segments):
            ax.axvspan(
                seg.start,
                seg.end,
                alpha=0.18,
                color="#2563eb",
                label="VAD Speech" if idx == 0 else None,
            )

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Amplitude")
    ax.set_xlim(0.0, max(features.duration_sec, 1e-3))
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, alpha=0.25)
    if vad_segments or speaker_turns:
        ax.legend(loc="upper right", fontsize="small", framealpha=0.85)

    fig.tight_layout()
    return fig


def plot_spectrogram(
    features: AudioFeatures,
    title: str = "Log-Power Spectrogram (dB)",
    figsize: tuple[float, float] = (10.0, 3.5),
) -> Figure:
    """Plot log-power STFT spectrogram in dB."""
    fig = _new_figure(figsize)
    ax = fig.add_subplot(1, 1, 1)

    times = features.spectrogram_times
    freqs = features.spectrogram_freqs
    t_end = float(times[-1]) if times.size > 0 else features.duration_sec
    f_end = float(freqs[-1]) if freqs.size > 0 else features.sample_rate / 2.0

    img = ax.imshow(
        features.spectrogram_db,
        origin="lower",
        aspect="auto",
        extent=(0.0, max(t_end, 1e-3), 0.0, max(f_end, 1.0)),
        cmap="magma",
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")

    fig.tight_layout()
    return fig


def plot_mfcc(
    features: AudioFeatures,
    title: str = "MFCC Features",
    figsize: tuple[float, float] = (10.0, 3.2),
) -> Figure:
    """Plot MFCC coefficient matrix over time."""
    fig = _new_figure(figsize)
    ax = fig.add_subplot(1, 1, 1)

    times = features.mfcc_times
    t_end = float(times[-1]) if times.size > 0 else features.duration_sec
    n_mfcc = int(features.mfcc.shape[0]) if features.mfcc.ndim == 2 else 1

    img = ax.imshow(
        features.mfcc,
        origin="lower",
        aspect="auto",
        extent=(0.0, max(t_end, 1e-3), 0.5, n_mfcc + 0.5),
        cmap="coolwarm",
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MFCC Index")
    ax.set_yticks(np.arange(1, n_mfcc + 1, max(1, n_mfcc // 6)))
    fig.colorbar(img, ax=ax)

    fig.tight_layout()
    return fig
