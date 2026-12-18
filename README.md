# MeetingAI: Intelligent Meeting Assistant

**Alexandria National University — Speech Recognition Final Project**

MeetingAI is a modular Python speech-processing backend that analyzes meeting audio recordings (WAV/MP3 or microphone input), detects speech with a configurable energy-based VAD, transcribes speech with baseline or AMI fine-tuned `openai/whisper-small.en` (plus automatic per-chunk multilingual transcription via `openai/whisper-small`), separates speaker turns with frozen `speechbrain/spkrec-ecapa-voxceleb` embeddings and `scikit-learn` K-Means clustering, aligns transcripts to speaker turns, and exposes a typed entry point (`MeetingAIPipeline`) for downstream GUI integration.

---

## Team Roster & Module Ownership

| Student Name | Student ID | Assigned Modules |
| :--- | :--- | :--- |
| **Omar Elsayed** | `2305057` | Dataset Preparation (`dataset.py`), Whisper Fine-Tuning (`finetune.py`) & Evaluation (`evaluation.py`) |
| **Malak Gehad** | `2305249` | Audio Processing (`audio.py`), Energy-Based VAD (`vad.py`) & Feature Visualization (`viz.py`) |
| **Ahd Osama** | `2305296` | Whisper Baseline (`asr.py`) & Multilingual Transcription (`openai/whisper-small`) |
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
  ├───────────────────────────────────────────────┐
  ▼                                               ▼
Whisper ASR (asr.py)                        Frozen ECAPA-TDNN (diarization.py)
• baseline:     whisper-small.en            • 1.5s windows / 0.5s hop inside VAD
• finetuned:    AMI bf16 checkpoint         • Mean-center + L2 norm
• multilingual: whisper-small (auto lang)   • scikit-learn K-Means (k = 2..4)
• Meeting timestamps + boundary dedup       • Temporal smoothing + turn merging
  └──────────────────────┬────────────────────────┘
                         ▼
      Timestamp-Overlap Alignment & Search/Export (alignment.py)
                         │
                         ▼
       GUI Integration Contract: MeetingAIPipeline (pipeline.py)
```

### Repository Structure

```text
meetingai-speech-recognition/
├── configs/
│   └── default.yaml                 # Fixed 44/8/8 AMI splits & default hyperparameters
├── src/meetingai/
│   ├── __init__.py                  # Public package exports
│   ├── config.py                    # Typed YAML config loader & split validation
│   ├── schemas.py                   # Pipeline dataclasses, validation & export/search helpers
│   ├── dataset.py                   # AMI download, XML annotation parser, overlap filter & manifests
│   ├── audio.py                     # Mono 16 kHz loading, normalization & acoustic features
│   ├── vad.py                       # Energy-based VAD, merging & <=30s splitting
│   ├── viz.py                       # Headless-safe Matplotlib figures (waveform/spec/MFCC)
│   ├── asr.py                       # Whisper baseline, fine-tuned & multilingual transcription
│   ├── diarization.py               # Frozen ECAPA-TDNN + K-Means speaker diarization
│   ├── alignment.py                 # Timestamp-overlap alignment & chronological ordering
│   ├── pipeline.py                  # Reusable MeetingAIPipeline entry point for GUI integration
│   ├── finetune.py                  # bf16 full fine-tuning (+ optional LoRA) on AMI
│   └── evaluation.py                # Held-out test WER (per-meeting & corpus) + Hungarian diarization
├── scripts/
│   ├── prepare_ami.py               # Resumable AMI downloader & manifest generator CLI
│   ├── train_whisper.py             # Whisper fine-tuning CLI (bf16 full FT / optional LoRA)
│   ├── evaluate_test.py             # Held-out 8-meeting ASR & diarization evaluation CLI
│   └── run_inference.py             # Single-file meeting transcription & diarization CLI
├── notebooks/
│   └── run_on_colab_a100.ipynb      # End-to-end Google Colab A100 training & evaluation runner
├── tests/
│   ├── test_phase1.py               # Split integrity, AMI XML parsing, overlap filter & schemas
│   ├── test_phase2.py               # Audio, VAD, ASR helpers, diarization, alignment & pipeline
│   └── test_phase3.py               # Whisper collator, leakage guard, WER, Hungarian eval & notebook
├── pyproject.toml
└── requirements.txt
```

---

## Fixed AMI Edinburgh Scenario Split (60 Meetings)

All four meeting parts (`a`, `b`, `c`, `d`) are kept together per session to prevent speaker and scenario leakage across splits:

- **Training (44 meetings):** `ES2002`, `ES2005–ES2010`, `ES2012–ES2013`, `ES2015–ES2016`
- **Validation (8 meetings):** `ES2003`, `ES2011`
- **Testing (8 meetings — evaluation only, never model input):** `ES2004`, `ES2014`

> **Simultaneous Speech Note:** `Mix-Headset.wav` is a single mono mixture and K-Means assigns one speaker label per window. Source separation is out of scope; overlapping speech is attributed to the dominant active speaker and reported alongside single-speaker and all-speech metrics during diarization evaluation.

---

## Local Setup & Testing

Install the package in editable mode and run the offline unit test suite (uses synthetic audio and mock XML fixtures, requiring no dataset or model downloads):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
pytest -v
```

*Note: Raw AMI datasets, audio recordings, and model checkpoints (`data/`, `audio/`, `annotations/`, `checkpoints/`, `*.wav`, `*.mp3`, `*.pt`, `*.bin`, `*.safetensors`, `*.zip`) are excluded from version control via `.gitignore`.*

---

## Training, Evaluation & Inference (Google Colab A100)

The complete GPU workflow—dataset staging on Google Drive + local NVMe, `bf16` Whisper fine-tuning, held-out test evaluation, visualization, and multilingual transcription—is orchestrated in [`notebooks/run_on_colab_a100.ipynb`](notebooks/run_on_colab_a100.ipynb).

Equivalent CLI commands for each stage:

```bash
# 1. Download AMI recordings + v1.6.2 annotations and generate train/val/test manifests
python scripts/prepare_ami.py \
  --audio-dir /content/drive/MyDrive/MeetingAI_Workspace/raw/audio \
  --annotations-dir /content/drive/MyDrive/MeetingAI_Workspace/raw/annotations \
  --manifests-dir /content/drive/MyDrive/MeetingAI_Workspace/manifests \
  --download --workers 2

# 2. Fine-tune openai/whisper-small.en in bf16 (add --use-lora for LoRA)
python scripts/train_whisper.py \
  --train-manifest /content/drive/MyDrive/MeetingAI_Workspace/manifests/train.json \
  --val-manifest /content/drive/MyDrive/MeetingAI_Workspace/manifests/val.json \
  --audio-dir /content/local_data/audio \
  --output-dir /content/drive/MyDrive/MeetingAI_Workspace/checkpoints/whisper_small_en_ami \
  --epochs 3 --lr 1e-5 --batch-size 16 --grad-accum 2 --save-dtype bf16 \
  --resume-from-checkpoint auto

# 3. Evaluate baseline vs. fine-tuned ASR (WER) and ECAPA + K-Means diarization on held-out test meetings
python scripts/evaluate_test.py \
  --audio-dir /content/local_data/audio \
  --annotations-dir /content/drive/MyDrive/MeetingAI_Workspace/raw/annotations \
  --finetuned-checkpoint /content/drive/MyDrive/MeetingAI_Workspace/checkpoints/whisper_small_en_ami/best_model \
  --results-dir /content/drive/MyDrive/MeetingAI_Workspace/results

# 4. Run end-to-end inference on a single meeting recording (--mode baseline | finetuned | multilingual)
python scripts/run_inference.py \
  --audio /path/to/meeting.wav \
  --num-speakers 4 \
  --mode finetuned \
  --checkpoint /content/drive/MyDrive/MeetingAI_Workspace/checkpoints/whisper_small_en_ami/best_model \
  --output-txt transcript.txt --output-json transcript.json
```
