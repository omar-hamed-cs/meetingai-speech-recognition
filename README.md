# MeetingAI: Intelligent Meeting Assistant

**Alexandria National University — Speech Recognition Final Project**

MeetingAI is a modular Python speech-processing system with a Streamlit interactive GUI (`app.py`) and typed backend (`MeetingAIPipeline`) that analyzes meeting audio recordings (WAV/MP3 or live microphone input), detects speech with a Validation-tuned energy-based VAD, transcribes speech with baseline or AMI fine-tuned `openai/whisper-small.en` (plus automatic per-chunk multilingual transcription via `openai/whisper-small`), separates speaker turns with frozen `speechbrain/spkrec-ecapa-voxceleb` embeddings and `scikit-learn` K-Means clustering, aligns transcripts to speaker turns, and provides waveform/spectrogram/MFCC visualization, real-time search/filtering, and TXT/JSON export.

---

## Team Roster & Module Ownership

| Student Name | Student ID | Assigned Modules |
| :--- | :--- | :--- |
| **Omar Elsayed** | `2305057` | Dataset Preparation (`dataset.py`), Whisper Fine-Tuning (`finetune.py`) & Evaluation (`evaluation.py`) |
| **Malak Gehad** | `2305249` | Audio Processing (`audio.py`), Energy-Based VAD (`vad.py`) & Feature Visualization (`viz.py`) |
| **Ahd Osama** | `2305296` | Whisper Baseline (`asr.py`) & Multilingual Transcription (`openai/whisper-small`) |
| **Amaal Hussein** | `2305280` | Speaker Diarization (`diarization.py`) & Transcript Alignment (`alignment.py`) |
| **Rana Walid** | `2305288` | **GUI & System Integration Lead** (`app.py`, `pipeline.py` integration, playback, search & export UI) |

---

## Architecture Overview

```text
Meeting Audio (WAV / MP3 / Live Microphone)
  │
  ▼
Mono 16 kHz + Normalization + Waveform / Spectrogram / MFCC (audio.py, viz.py)
  │
  ▼
Validation-Tuned Energy-Based VAD -> Interval Merging -> <=30s Chunking (vad.py)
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
   MeetingAIPipeline (pipeline.py) ──▶ Streamlit Interactive GUI (app.py)
```

### Repository Structure

```text
meetingai-speech-recognition/
├── app.py                           # Streamlit GUI (upload/mic, playback, plots, search & export)
├── configs/
│   └── default.yaml                 # Fixed 44/8/8 AMI splits & Validation-tuned VAD hyperparameters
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
│   └── evaluation.py                # Validation VAD tuning, held-out test WER & Hungarian diarization
├── scripts/
│   ├── prepare_ami.py               # Resumable AMI downloader & manifest generator CLI
│   ├── train_whisper.py             # Whisper fine-tuning CLI (bf16 full FT / optional LoRA)
│   ├── tune_vad.py                  # Validation-only energy VAD sensitivity tuning CLI
│   ├── evaluate_test.py             # Held-out 8-meeting ASR & diarization evaluation CLI
│   └── run_inference.py             # Single-file meeting transcription & diarization CLI
├── MeetingAI_Final_Report.pdf       # Full technical report with metrics, plots & system design
├── notebooks/
│   └── meetingai_pipeline.ipynb     # End-to-end MeetingAI training, evaluation & demo notebook
├── results/
│   ├── split_ids.json               # Fixed 44/8/8 AMI Edinburgh scenario splits
│   ├── training_config.json         # Full fine-tuning hyperparameters & training summary
│   ├── validation_wer_history.json  # Validation WER & loss trajectory across eval steps
│   ├── best_vad_config.json         # Validation-tuned energy VAD parameters & sweep table
│   ├── evaluation_summary.json      # Per-meeting & corpus-level Test ASR + diarization metrics
│   ├── evaluation_report.md         # Markdown summary of held-out test evaluation
│   └── example_transcripts/         # Sample baseline & fine-tuned transcripts (TXT & JSON)
├── tests/
│   ├── test_dataset_and_config.py   # Split integrity, AMI XML parsing, overlap filter, downloader & schemas
│   ├── test_pipeline_modules.py     # Audio, VAD, ASR helpers, diarization, alignment & pipeline
│   ├── test_finetune_and_evaluation.py  # Whisper collator, leakage guard, VAD tuning, WER, Hungarian eval & notebook
│   └── test_gui.py                  # Offline GUI tests (helpers, validation, mocked ok/no_speech/error states)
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

## Quantitative Evaluation Results

All results below are reproduced in [`notebooks/meetingai_pipeline.ipynb`](notebooks/meetingai_pipeline.ipynb) using the fixed 44/8/8 AMI split with Whisper `EnglishTextNormalizer` applied identically to references and hypotheses.

### 1. Whisper Fine-Tuning Validation WER (`ES2003a–d`, `ES2011a–d`)

Fine-tuned `openai/whisper-small.en` for 3 epochs (`bf16`, `lr = 1e-5`, effective batch size `32`) on non-overlapping training segments from the 44 training meetings:

| Eval Step | Epoch | Validation WER (%) | Notes |
| ---: | ---: | ---: | :--- |
| `52` | `0.50` | `10.19%` | First half-epoch checkpoint |
| `104` | `0.99` | `9.39%` | End of epoch 1 |
| `156` | `1.49` | `9.55%` | Mid epoch 2 |
| `208` | `1.98` | `9.27%` | End of epoch 2 |
| `260` | `2.48` | `9.42%` | Mid epoch 3 |
| **`312`** | **`2.97`** | **`9.23%`** | **Best checkpoint (`9.2258%`), exported to `best_model/`** |

### 2. Validation-Only Energy VAD Tuning (`ES2003a–d`, `ES2011a–d`)

Swept 73 adaptive energy VAD configurations strictly on the 8 Validation meetings (False Alarm constraint `<= 15.0%`). The winning parameters (`adaptive_percentile = 5.0`, `adaptive_multiplier = 1.4`, `adaptive_min_floor = 0.002`, `hangover_sec = 0.25`, `min_speech_sec = 0.20`) have been promoted into `configs/default.yaml` so both CLI and GUI use them out of the box:

| VAD Configuration | Missed Speech (%) | False Alarm (%) | Speech F1 (%) | VAD Chunks |
| :--- | ---: | ---: | ---: | ---: |
| Untuned Baseline (`pctl=15, mult=2.5, floor=0.005`) | `16.08%` | `3.39%` | `89.22%` | `3,336` |
| **Validation-Tuned (`pctl=5, mult=1.4, floor=0.002`)** | **`4.85%`** | **`8.22%`** | **`92.69%`** | **`2,783`** |

### 3. Held-Out Test ASR Results: Baseline vs. Fine-Tuned (`ES2004a–d`, `ES2014a–d`)

Evaluated on all 8 held-out test meetings (`45,460` reference words) with identical Validation-tuned VAD chunks and identical decoding settings (test XML annotations used strictly for scoring):

| Meeting | Ref Words | Baseline WER (%) | Fine-Tuned WER (%) | Abs Δ WER (pp) | Baseline Time (s) | Fine-Tuned Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ES2004a` | 2,676 | 25.00% | 16.78% | +8.22 | 32.62 | 18.11 |
| `ES2004b` | 6,819 | 22.39% | 14.93% | +7.46 | 33.94 | 41.09 |
| `ES2004c` | 7,127 | 22.55% | 16.44% | +6.10 | 38.24 | 44.89 |
| `ES2004d` | 6,295 | 31.15% | 23.97% | +7.18 | 31.01 | 37.42 |
| `ES2014a` | 2,200 | 26.00% | 19.55% | +6.45 | 13.61 | 17.99 |
| `ES2014b` | 6,104 | 28.67% | 21.87% | +6.80 | 30.87 | 39.88 |
| `ES2014c` | 6,459 | 29.90% | 20.41% | +9.49 | 32.56 | 38.44 |
| `ES2014d` | 7,780 | 36.36% | 23.83% | +12.53 | 38.27 | 49.62 |
| **CORPUS (word-weighted)** | **45,460** | **28.26%** | **19.98%** | **+8.27** | **251.11** | **287.44** |

- **Corpus-Level WER Reduction:** `+8.27` percentage points (**`+29.28%` relative reduction**).

### 4. Held-Out Test Speaker Diarization (`k = 4`, Hungarian Label Matching)

Frozen `speechbrain/spkrec-ecapa-voxceleb` embeddings + `scikit-learn` K-Means evaluated on a 100 ms grid with Hungarian 1-to-1 speaker label matching:

| Meeting | Single-Spk Acc (%) | Voiced Single-Spk Acc (%) | All-Speech Acc w/ Overlap (%) | Ref Overlap (%) | Missed Speech (%) | False Alarm (%) | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ES2004a` | 89.65% | 94.70% | 89.65% | 17.12% | 4.50% | 13.26% | 6.97 |
| `ES2004b` | 94.10% | 97.81% | 94.40% | 10.68% | 3.44% | 9.12% | 3.00 |
| `ES2004c` | 92.33% | 97.80% | 92.83% | 12.33% | 5.12% | 5.10% | 2.67 |
| `ES2004d` | 88.44% | 94.92% | 88.54% | 17.29% | 6.09% | 8.62% | 2.30 |
| `ES2014a` | 80.89% | 86.33% | 80.50% | 11.76% | 5.68% | 13.45% | 1.21 |
| `ES2014b` | 91.75% | 96.38% | 91.94% | 9.87% | 4.46% | 9.46% | 2.55 |
| `ES2014c` | 92.28% | 96.57% | 92.38% | 12.87% | 4.04% | 8.78% | 2.59 |
| `ES2014d` | 90.22% | 93.43% | 90.77% | 12.29% | 3.04% | 9.47% | 3.66 |
| **CORPUS (frame-weighted)** | **90.78%** | **95.41%** | **91.00%** | **12.70%** | **4.39%** | **9.11%** | **24.94** |

---

## Local Setup & Testing

Install the package in editable mode and run the offline unit test suite (uses synthetic audio, mock XML fixtures, and mocked pipelines, requiring no dataset or model downloads):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
pytest -v
```

*Note: Raw AMI datasets, audio recordings, evaluation caches, and model checkpoints (`data/`, `audio/`, `annotations/`, `checkpoints/`, `eval_cache/`, `*.wav`, `*.mp3`, `*.pt`, `*.bin`, `*.safetensors`, `*.zip`) are excluded from version control via `.gitignore`.*

---

## Launching the Interactive GUI (Streamlit)

Start the MeetingAI web interface locally from the repository root:

```bash
streamlit run app.py
```

### Using the GUI
1. **Upload or Record Audio:** Upload any **WAV** or **MP3** meeting recording (or record live via the built-in microphone input when supported by your Streamlit version) and preview it with the embedded audio player.
2. **Select Speaker Count & ASR Mode (Sidebar):**
   - **Speaker count (`k = 2..4`):** Choose the expected number of speakers for ECAPA-TDNN + K-Means diarization.
   - **Baseline (`openai/whisper-small.en`):** Runs pretrained English Whisper directly.
   - **Fine-Tuned (`AMI whisper-small.en`):** Enter either:
     - a **local checkpoint directory path** containing your exported `best_model/` files (e.g., `checkpoints/whisper_small_en_ami/best_model`), **or**
     - a **Hugging Face Hub repository ID** (e.g., `your-username/whisper-small-en-ami`).
     - *(Tip: You can also set `asr.finetuned_checkpoint` in `configs/default.yaml` so the path is pre-filled automatically on launch.)*
   - **Multilingual (`Auto Language Detection`):** Uses `openai/whisper-small` to automatically detect the spoken language per speech chunk and transcribe in that detected language (no manual language selection required).
3. **Optional Advanced VAD Settings:** Expand **Advanced VAD Settings** in the sidebar to inspect or adjust the Validation-tuned energy VAD parameters loaded from `configs/default.yaml`.
4. **Explore Visualizations, Search & Export:** Inspect the **Waveform (with speaker-turn shading)**, **Log-Power Spectrogram (dB)**, and **MFCC Features** tabs; filter the chronological transcript in real time by **keyword**, **speaker**, or **detected language**; and export cleanly as **TXT** or **JSON**.

---

## End-to-End Training, Evaluation & Inference

The full MeetingAI workflow—AMI corpus preparation, Whisper fine-tuning, validation-only VAD sensitivity tuning, held-out test ASR and diarization evaluation, audio feature visualization, and multilingual transcription—is organized in [`notebooks/meetingai_pipeline.ipynb`](notebooks/meetingai_pipeline.ipynb). A CUDA GPU runtime is recommended for fine-tuning and full held-out test evaluation.

Equivalent CLI commands for each stage:

```bash
# 1. Download AMI recordings + v1.6.2 annotations and generate train/val/test manifests
python scripts/prepare_ami.py \
  --audio-dir /path/to/workspace/raw/audio \
  --annotations-dir /path/to/workspace/raw/annotations \
  --manifests-dir /path/to/workspace/manifests \
  --download --workers 2

# 2. Fine-tune openai/whisper-small.en in bf16 (add --use-lora for LoRA)
python scripts/train_whisper.py \
  --train-manifest /path/to/workspace/manifests/train.json \
  --val-manifest /path/to/workspace/manifests/val.json \
  --audio-dir /path/to/local_audio \
  --output-dir /path/to/workspace/checkpoints/whisper_small_en_ami \
  --epochs 3 --lr 1e-5 --batch-size 16 --grad-accum 2 --save-dtype bf16 \
  --resume-from-checkpoint auto

# 3. Tune energy VAD sensitivity strictly on the 8 Validation meetings (ES2003a–d, ES2011a–d)
python scripts/tune_vad.py \
  --audio-dir /path/to/local_audio \
  --annotations-dir /path/to/workspace/raw/annotations \
  --output /path/to/workspace/results/best_vad_config.json

# 4. Evaluate baseline vs. fine-tuned ASR (WER) and ECAPA + K-Means diarization on held-out test meetings
python scripts/evaluate_test.py \
  --audio-dir /path/to/local_audio \
  --annotations-dir /path/to/workspace/raw/annotations \
  --finetuned-checkpoint /path/to/workspace/checkpoints/whisper_small_en_ami/best_model \
  --vad-config /path/to/workspace/results/best_vad_config.json \
  --results-dir /path/to/workspace/results \
  --force-rerun

# 5. Run end-to-end inference on a single meeting recording (--mode baseline | finetuned | multilingual)
python scripts/run_inference.py \
  --audio /path/to/meeting.wav \
  --num-speakers 4 \
  --mode finetuned \
  --checkpoint /path/to/workspace/checkpoints/whisper_small_en_ami/best_model \
  --output-txt transcript.txt --output-json transcript.json
```
