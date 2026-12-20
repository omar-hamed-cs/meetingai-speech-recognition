# MeetingAI Held-Out Test Evaluation Report

## 1. Evaluation Protocol
- **Test Meetings (8):** `ES2004a, ES2004b, ES2004c, ES2004d, ES2014a, ES2014b, ES2014c, ES2014d`
- **Baseline ASR Model:** `openai/whisper-small.en`
- **Fine-Tuned ASR Model:** `/content/drive/MyDrive/MeetingAI_Workspace/checkpoints/whisper_small_en_ami/best_model`
- **Text Normalization:** Whisper `EnglishTextNormalizer` (applied identically to references and both models).
- **Fairness Guarantee:** Identical energy-based VAD segments (`<=30s`) and identical decoding parameters; test XML annotations are used **strictly for evaluation**, never as model input.

## 2. Held-Out Test ASR Results (Baseline vs. Fine-Tuned)

| Meeting | Ref Words | Baseline WER (%) | Fine-Tuned WER (%) | Abs Δ WER (pp) | Baseline Time (s) | Fine-Tuned Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ES2004a` | 2676 | 25.00% | 16.78% | +8.22 | 32.62 | 18.11 |
| `ES2004b` | 6819 | 22.39% | 14.93% | +7.46 | 33.94 | 41.09 |
| `ES2004c` | 7127 | 22.55% | 16.44% | +6.10 | 38.24 | 44.89 |
| `ES2004d` | 6295 | 31.15% | 23.97% | +7.18 | 31.01 | 37.42 |
| `ES2014a` | 2200 | 26.00% | 19.55% | +6.45 | 13.61 | 17.99 |
| `ES2014b` | 6104 | 28.67% | 21.87% | +6.80 | 30.87 | 39.88 |
| `ES2014c` | 6459 | 29.90% | 20.41% | +9.49 | 32.56 | 38.44 |
| `ES2014d` | 7780 | 36.36% | 23.83% | +12.53 | 38.27 | 49.62 |
| **CORPUS (word-weighted)** | **45460** | **28.26%** | **19.98%** | **+8.27** | **251.11** | **287.44** |

- **Corpus-Level WER Reduction:** `+8.27` percentage points (`+29.28%` relative).

## 3. Speaker Diarization Evaluation (`k = 4`, Hungarian Label Matching)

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

### Overlapping Speech Handling
AMI Mix-Headset recordings are single-channel mixtures and K-Means assigns one hard speaker label per speech window (source separation is out of scope). During diarization evaluation on a 100 ms grid, optimal 1-to-1 speaker label matching (Hungarian algorithm) is solved on single-speaker reference frames. We report: (1) primary label-matched accuracy over single-speaker (non-overlapping) reference speech, (2) secondary accuracy over all reference speech where overlapping frames count as matched if the predicted speaker matches any active reference speaker, and (3) exact reference overlap %, missed-speech rate, and false-alarm rate.
