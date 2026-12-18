# MeetingAI: Intelligent Meeting Assistant

**Alexandria National University — Speech Recognition Final Project**

MeetingAI is a modular Python speech-processing backend that analyzes meeting audio recordings (WAV/MP3 or microphone input), detects speech with an energy-based VAD, transcribes speech with baseline or AMI fine-tuned `openai/whisper-small.en` (plus automatic per-chunk multilingual transcription with `openai/whisper-small`), separates speaker turns via frozen `speechbrain/spkrec-ecapa-voxceleb` embeddings and `scikit-learn` K-Means clustering, aligns transcripts to speaker turns, and exposes a clean typed entry point (`pipeline.py`) for GUI integration.

---

## Team Roster & Module Ownership

> Default module assignments combining Section 7 roles across 5 team members (editable as needed).

| Student Name | Student ID | Assigned Modules |
| :--- | :--- | :--- |
| **Omar Elsayed** | `2305057` | Dataset Preparation (`dataset.py`), Whisper Fine-Tuning (`finetune.py`) & Evaluation (`evaluation.py`) |
| **Malak Gehad** | `2305249` | Audio Processing (`audio.py`), Energy-Based VAD (`vad.py`) & Feature Visualization (`viz.py`) |
| **Ahd Osama** | `2305296` | Whisper Baseline (`asr.py`) & Section 8 Multilingual Bonus (`openai/whisper-small`) |
| **Amaal Hussein** | `2305280` | Speaker Diarization (`diarization.py`) & Transcript Alignment (`alignment.py`) |
| **Rana Walid** | `2305288` | **GUI & System Integration Lead** (`pipeline.py` integration, playback, search & export UI) |

---

## Architecture Overview

```text
Meeting Audio (WAV / MP3 / Microphone)
  │
  ▼
Mono 16 kHz + Normalization + Waveform / Spectrogram / MFCC (audio.py, viz.py)
  │
  ▼
Configurable Energy-Based VAD -> Interval Merging -> <=30s Chunking (vad.py)
  ├─────────────────────────────────────────┐
  ▼                                         ▼
Whisper ASR (asr.py)                  Frozen ECAPA-TDNN (diarization.py)
• baseline:     whisper-small.en      • 1.5s windows / 0.5s hop inside VAD
• finetuned:    AMI bf16 checkpoint   • Mean-center + L2 norm
• multilingual: whisper-small (Sec.8) • scikit-learn K-Means (k = 2..4)
• Meeting timestamps + dedup          • Temporal smoothing + turn merging
  └────────────────────┬────────────────────┘
                       ▼
     Timestamp-Overlap Alignment & Search/Export (alignment.py)
                       │
                       ▼
      GUI Integration Contract: MeetingAIPipeline (pipeline.py)
```

### Repository Structure

```text
meetingai-speech-recognition/
├── configs/default.yaml         # Fixed 44/8/8 AMI splits & default hyperparameters
├── src/meetingai/
│   ├── config.py                # Typed YAML config loader & split validation
│   ├── schemas.py               # Public GUI contract dataclasses & export/search helpers
│   ├── dataset.py               # AMI download, ElementTree XML parser, overlap filter & manifests
│   ├── audio.py                 # [Phase 2] Mono 16 kHz loading, normalization & acoustic features
│   ├── vad.py                   # [Phase 2] Energy-based VAD, merging & <=30s splitting
│   ├── viz.py                   # [Phase 2] Optional Matplotlib figures (waveform/spec/MFCC)
│   ├── asr.py                   # [Phase 2] Whisper baseline, fine-tuned & multilingual inference
│   ├── diarization.py           # [Phase 2] Frozen ECAPA-TDNN + K-Means diarization
│   ├── alignment.py             # [Phase 2] Timestamp-overlap alignment & chronological ordering
│   ├── pipeline.py              # [Phase 2] Reusable MeetingAIPipeline entry point for GUI
│   ├── finetune.py              # [Phase 3] bf16 full fine-tuning (+ optional LoRA) on AMI
│   └── evaluation.py            # [Phase 3] Fair test WER (per-meeting & corpus) + Hungarian diarization
├── scripts/
│   └── prepare_ami.py           # Resumable AMI downloader & manifest generator CLI
├── notebooks/                   # [Phase 3] Thin Colab A100 runner with Google Drive persistence
├── tests/                       # Fast local unit tests (synthetic audio & mock XML)
└── results/                     # Lightweight JSON/Markdown metrics & sample transcripts
```

---

## Fixed AMI Edinburgh Scenario Split (60 Meetings)

All four parts (`a`, `b`, `c`, `d`) are kept together per session with zero session leakage:

- **Training (44 meetings):** `ES2002`, `ES2005–ES2010`, `ES2012–ES2013`, `ES2015–ES2016`
- **Validation (8 meetings):** `ES2003`, `ES2011`
- **Testing (8 meetings — evaluation only, never model input):** `ES2004`, `ES2014`

> **Simultaneous Speech Limitation:** `Mix-Headset.wav` is a single mono mixture and K-Means assigns a single speaker label per window. Source separation is not performed; overlapping speech is assigned to the dominant overlapping speaker and documented in evaluation outputs.

---

## Development & Execution Workflow

### 1. Local Development (MacBook — Lightweight Only)
Do **not** download the full 3.5 GB AMI dataset or run Whisper fine-tuning locally. Keep local execution to code editing, configuration, and unit tests:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -v
```

### 2. Heavy Compute (Google Colab A100 + Google Drive Persistence)
Full dataset download, Whisper fine-tuning (`bf16`), and 8-meeting test evaluation run on Colab A100 while persisting `audio/`, `annotations/`, `manifests/`, and `checkpoints/` on Google Drive (never committed to GitHub):

```bash
# Inside Colab A100 (after mounting Google Drive):
git clone https://github.com/omar-hamed-cs/meetingai-speech-recognition.git
cd meetingai-speech-recognition
pip install -r requirements.txt
pip install -e . --no-deps

# Download 60 AMI WAVs + v1.6.2 manual annotations and build train/val/test manifests
python scripts/prepare_ami.py \
  --audio-dir /content/drive/MyDrive/MeetingAI_Workspace/raw/audio \
  --annotations-dir /content/drive/MyDrive/MeetingAI_Workspace/raw/annotations \
  --manifests-dir /content/drive/MyDrive/MeetingAI_Workspace/manifests \
  --download
```

---

## Git Safety Policy

Large media files, datasets, and model weights (`data/`, `audio/`, `annotations/`, `checkpoints/`, `*.wav`, `*.mp3`, `*.pt`, `*.bin`, `*.safetensors`, `*.zip`) are strictly excluded via `.gitignore`. Only lightweight code, configs, tests, and small JSON/Markdown reports belong in GitHub.
