"""Whisper fine-tuning pipeline for AMI Meeting Corpus (bf16 full FT & optional LoRA).

Implements Section 5:
- Reads Phase 1 train/val JSON manifests and slices 16 kHz mono audio on the fly from
  local NVMe storage (`--audio-dir`), strictly enforcing zero test-session leakage.
- Pads log-Mel input features and tokenized labels with a custom `WhisperDataCollator`
  that masks ONLY padding positions to -100 via `attention_mask.ne(1)` (strictly
  preserving the real `eos_token_id` when `pad_token_id == eos_token_id`).
- Trains `openai/whisper-small.en` via Hugging Face `Seq2SeqTrainer` with validation
  WER checkpoint selection, auto-resume, and bf16/fp16 `safetensors` export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import inspect
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any, Sequence

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from meetingai.config import AMISplitConfig, FineTuneConfig, MeetingAIConfig
from meetingai.evaluation import compute_corpus_wer, compute_word_errors

logger = logging.getLogger(__name__)

_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


# ---------------------------------------------------------------------------
# Strict leakage guard & manifest loading
# ---------------------------------------------------------------------------


def load_manifest_clips(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load clip records from a Phase 1 `train.json` or `val.json` manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if payload.get("usage") == "evaluation_only" or payload.get("split") == "test":
            raise ValueError(
                f"Refusing to load evaluation-only test manifest for training: {path}"
            )
        clips = payload.get("clips", [])
    elif isinstance(payload, list):
        clips = payload
    else:
        raise ValueError(f"Unrecognized manifest JSON structure in {path}")
    return list(clips)


def _session_id_from_meeting(meeting_id: str) -> str:
    return meeting_id[:-1] if len(meeting_id) >= 2 and meeting_id[-1].isalpha() else meeting_id


def assert_no_test_leakage(
    train_clips: Sequence[dict[str, Any]],
    val_clips: Sequence[dict[str, Any]],
    splits: AMISplitConfig | None = None,
) -> None:
    """Strictly verify zero held-out test meetings/sessions appear in train or val."""
    split_cfg = splits or AMISplitConfig()
    test_meetings = set(split_cfg.test_meetings)
    test_sessions = set(split_cfg.test_sessions)

    train_meetings = {str(c["meeting_id"]) for c in train_clips if "meeting_id" in c}
    val_meetings = {str(c["meeting_id"]) for c in val_clips if "meeting_id" in c}

    train_sessions = {_session_id_from_meeting(m) for m in train_meetings}
    val_sessions = {_session_id_from_meeting(m) for m in val_meetings}

    leaked_train = (train_meetings & test_meetings) | (train_sessions & test_sessions)
    if leaked_train:
        raise ValueError(
            f"Test data leakage detected in training manifest: {sorted(leaked_train)}"
        )

    leaked_val = (val_meetings & test_meetings) | (val_sessions & test_sessions)
    if leaked_val:
        raise ValueError(
            f"Test data leakage detected in validation manifest: {sorted(leaked_val)}"
        )

    train_val_overlap = train_meetings & val_meetings
    if train_val_overlap:
        raise ValueError(
            f"Meeting overlap detected between train and validation manifests: "
            f"{sorted(train_val_overlap)}"
        )


# ---------------------------------------------------------------------------
# On-the-fly NVMe audio-slicing PyTorch Dataset
# ---------------------------------------------------------------------------


def read_audio_slice_16k(
    wav_path: str | Path,
    start_time: float,
    end_time: float,
    target_sr: int = 16000,
) -> np.ndarray:
    """Seek directly into `wav_path` and decode only `[start_time, end_time]` as mono 16 kHz."""
    with sf.SoundFile(str(wav_path), mode="r") as snd:
        orig_sr = int(snd.samplerate)
        start_frame = max(0, int(round(start_time * orig_sr)))
        end_frame = min(len(snd), int(round(end_time * orig_sr)))
        n_frames = max(1, end_frame - start_frame)
        snd.seek(start_frame)
        audio = snd.read(frames=n_frames, dtype="float32", always_2d=True)

    mono = (
        audio[:, 0]
        if audio.shape[1] == 1
        else np.mean(audio, axis=1, dtype=np.float32)
    )
    if orig_sr != target_sr and mono.size > 0:
        mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr).astype(
            np.float32, copy=False
        )
    return np.ascontiguousarray(mono, dtype=np.float32)


class AMISegmentDataset(Dataset):
    """PyTorch Dataset slicing AMI clips directly from NVMe WAVs on the fly."""

    def __init__(
        self,
        clips: Sequence[dict[str, Any]],
        processor: Any,
        audio_dir: str | Path | None = None,
        target_sr: int = 16000,
        max_label_length: int = 448,
    ) -> None:
        self.clips = list(clips)
        self.processor = processor
        self.audio_dir = Path(audio_dir) if audio_dir is not None else None
        self.target_sr = int(target_sr)
        self.max_label_length = int(max_label_length)

    def __len__(self) -> int:
        return len(self.clips)

    def _resolve_wav_path(self, clip: dict[str, Any]) -> Path:
        if self.audio_dir is not None:
            candidate = self.audio_dir / f"{clip['meeting_id']}.Mix-Headset.wav"
            if candidate.is_file():
                return candidate
        return Path(clip["audio_path"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        clip = self.clips[idx]
        wav_path = self._resolve_wav_path(clip)
        waveform = read_audio_slice_16k(
            wav_path=wav_path,
            start_time=float(clip["start_time"]),
            end_time=float(clip["end_time"]),
            target_sr=self.target_sr,
        )
        input_features = self.processor.feature_extractor(
            waveform,
            sampling_rate=self.target_sr,
        ).input_features[0]

        label_ids = self.processor.tokenizer(
            str(clip["text"]),
            truncation=True,
            max_length=self.max_label_length,
        ).input_ids

        return {
            "input_features": input_features,
            "labels": label_ids,
        }


# ---------------------------------------------------------------------------
# Custom Whisper Collator (masks ONLY padding to -100, preserves real EOS)
# ---------------------------------------------------------------------------


@dataclass
class WhisperDataCollator:
    """Pad Whisper log-Mel features and labels without masking the real `eos_token_id`."""

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_feats = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_feats, return_tensors="pt"
        )

        label_feats = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_feats, return_tensors="pt"
        )

        # CRITICAL: In Whisper, pad_token_id == eos_token_id (50256).
        # Mask ONLY positions where attention_mask != 1 so the true EOS token stays
        # unmasked in the cross-entropy loss while padded tail positions become -100.
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )

        # Strip leading BOS / decoder_start_token_id if tokenizer prepended it,
        # because WhisperForConditionalGeneration shifts labels right and prepends it.
        if (
            labels.ndim == 2
            and labels.shape[1] > 0
            and bool((labels[:, 0] == self.decoder_start_token_id).all().cpu().item())
        ):
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ---------------------------------------------------------------------------
# Checkpoint discovery & Seq2SeqTrainer execution (Colab A100 ready)
# ---------------------------------------------------------------------------


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return path to the highest-step `checkpoint-*` subdirectory, or None."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in root.iterdir():
        if child.is_dir():
            match = _CKPT_DIR_RE.match(child.name)
            if match:
                candidates.append((int(match.group(1)), child))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return str(candidates[-1][1])


def _resolve_save_dtype(save_dtype: str) -> torch.dtype:
    normalized = save_dtype.strip().lower()
    if normalized in ("bf16", "bfloat16"):
        return torch.bfloat16
    if normalized in ("fp16", "float16"):
        return torch.float16
    if normalized in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported save_dtype {save_dtype!r}; choose bf16, fp16, or fp32.")


def train_whisper_on_ami(
    train_manifest: str | Path,
    val_manifest: str | Path,
    output_dir: str | Path,
    config: MeetingAIConfig | None = None,
    audio_dir: str | Path | None = None,
    use_lora: bool | None = None,
    num_train_epochs: float | None = None,
    learning_rate: float | None = None,
    per_device_train_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    eval_steps: int | None = None,
    save_dtype: str | None = None,
    resume_from_checkpoint: str | None = "auto",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    dataloader_num_workers: int = 2,
) -> dict[str, Any]:
    """Fine-tune `openai/whisper-small.en` on AMI non-overlapping train/val clips."""
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    cfg = config or MeetingAIConfig()
    ft_cfg: FineTuneConfig = cfg.finetune

    eff_use_lora = ft_cfg.use_lora if use_lora is None else bool(use_lora)
    eff_epochs = (
        float(ft_cfg.num_train_epochs)
        if num_train_epochs is None
        else float(num_train_epochs)
    )
    eff_lr = float(ft_cfg.learning_rate) if learning_rate is None else float(learning_rate)
    eff_bs = (
        int(ft_cfg.per_device_train_batch_size)
        if per_device_train_batch_size is None
        else int(per_device_train_batch_size)
    )
    eff_grad_accum = (
        int(ft_cfg.gradient_accumulation_steps)
        if gradient_accumulation_steps is None
        else int(gradient_accumulation_steps)
    )
    eff_save_dtype = save_dtype or ft_cfg.save_dtype

    set_seed(ft_cfg.seed)

    # 1. Load manifests and enforce strict zero test leakage
    train_clips = load_manifest_clips(train_manifest)
    val_clips = load_manifest_clips(val_manifest)
    assert_no_test_leakage(train_clips, val_clips, splits=cfg.ami.splits)

    if max_train_samples is not None:
        train_clips = train_clips[:max_train_samples]
    if max_val_samples is not None:
        val_clips = val_clips[:max_val_samples]

    if not train_clips or not val_clips:
        raise ValueError(
            f"Empty dataset after loading manifests: train={len(train_clips)}, val={len(val_clips)}"
        )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    best_model_dir = out_root / "best_model"

    # 2. Load Whisper processor and base model
    base_model_id = cfg.asr.baseline_model_id
    logger.info("Loading processor and base model '%s'...", base_model_id)
    processor = WhisperProcessor.from_pretrained(base_model_id)
    model = WhisperForConditionalGeneration.from_pretrained(base_model_id)

    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.forced_decoder_ids = None
        model.generation_config.suppress_tokens = []

    if ft_cfg.apply_spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_feature_prob = 0.04

    if eff_use_lora:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=ft_cfg.lora_r,
            lora_alpha=ft_cfg.lora_alpha,
            lora_dropout=ft_cfg.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    # 3. Build NVMe on-the-fly datasets and EOS-safe collator
    max_target_pos = int(getattr(model.config, "max_target_positions", 448))
    train_dataset = AMISegmentDataset(
        clips=train_clips,
        processor=processor,
        audio_dir=audio_dir,
        target_sr=cfg.audio.target_sr,
        max_label_length=max_target_pos,
    )
    val_dataset = AMISegmentDataset(
        clips=val_clips,
        processor=processor,
        audio_dir=audio_dir,
        target_sr=cfg.audio.target_sr,
        max_label_length=max_target_pos,
    )
    collator = WhisperDataCollator(
        processor=processor,
        decoder_start_token_id=int(model.config.decoder_start_token_id),
    )

    # 4. Determine precision and 0.5-epoch evaluation cadence
    cuda_available = torch.cuda.is_available()
    use_bf16 = bool(ft_cfg.bf16 and cuda_available and torch.cuda.is_bf16_supported())
    use_fp16 = bool(not use_bf16 and cuda_available)

    effective_batch = max(1, eff_bs * eff_grad_accum)
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / effective_batch))
    computed_eval_steps = (
        int(eval_steps) if eval_steps is not None else max(1, steps_per_epoch // 2)
    )

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        pred_ids = eval_pred.predictions
        label_ids = eval_pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        label_ids = np.where(
            label_ids != -100, label_ids, processor.tokenizer.pad_token_id
        )
        pred_texts = processor.batch_decode(pred_ids, skip_special_tokens=True)
        ref_texts = processor.batch_decode(label_ids, skip_special_tokens=True)

        breakdowns = [
            compute_word_errors(ref, pred, normalize=True)
            for ref, pred in zip(ref_texts, pred_texts)
        ]
        corpus = compute_corpus_wer(breakdowns)
        return {"wer": round(corpus.wer * 100.0, 4)}

    # Handle transformers >=4.46 (`eval_strategy`) vs older (`evaluation_strategy`)
    args_sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_strategy_key = (
        "eval_strategy" if "eval_strategy" in args_sig else "evaluation_strategy"
    )

    training_kwargs: dict[str, Any] = {
        "output_dir": str(out_root),
        "per_device_train_batch_size": eff_bs,
        "per_device_eval_batch_size": int(ft_cfg.per_device_eval_batch_size),
        "gradient_accumulation_steps": eff_grad_accum,
        "learning_rate": eff_lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": float(ft_cfg.warmup_ratio),
        "weight_decay": float(ft_cfg.weight_decay),
        "max_grad_norm": float(ft_cfg.max_grad_norm),
        "num_train_epochs": eff_epochs,
        "bf16": use_bf16,
        "fp16": use_fp16,
        eval_strategy_key: "steps",
        "eval_steps": computed_eval_steps,
        "save_strategy": "steps",
        "save_steps": computed_eval_steps,
        "save_total_limit": int(ft_cfg.save_total_limit),
        "logging_steps": max(1, min(50, computed_eval_steps // 2)),
        "predict_with_generate": True,
        "generation_max_length": int(cfg.asr.max_new_tokens),
        "generation_num_beams": int(cfg.asr.beam_size),
        "load_best_model_at_end": True,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        "remove_unused_columns": False,
        "dataloader_num_workers": int(dataloader_num_workers),
        "dataloader_pin_memory": cuda_available,
        "report_to": [],
        "seed": int(ft_cfg.seed),
    }

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": collator,
        "compute_metrics": compute_metrics,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    # 5. Resolve auto-resume checkpoint if present
    resume_arg: str | None
    if resume_from_checkpoint == "auto":
        resume_arg = find_latest_checkpoint(out_root)
        if resume_arg:
            logger.info("Auto-resuming training from latest checkpoint: %s", resume_arg)
    else:
        resume_arg = resume_from_checkpoint

    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    train_runtime_sec = round(time.perf_counter() - t0, 2)

    # 6. Save final best checkpoint in bf16/fp16 safetensors + processor
    best_model_dir.mkdir(parents=True, exist_ok=True)
    export_dtype = _resolve_save_dtype(eff_save_dtype)

    best_model = trainer.model
    best_model.config.use_cache = True
    if eff_use_lora:
        # Save both LoRA adapter and merged standalone weights cleanly? Save standard PEFT
        # adapter + processor so WhisperASR's automatic LoRA loader handles it seamlessly.
        best_model.save_pretrained(str(best_model_dir), safe_serialization=True)
    else:
        best_model.to(dtype=export_dtype).save_pretrained(
            str(best_model_dir),
            safe_serialization=True,
        )
    processor.save_pretrained(str(best_model_dir))

    # 7. Extract validation WER history & write training_config.json
    val_history = [
        {
            "step": int(entry["step"]),
            "epoch": round(float(entry.get("epoch", 0.0)), 4),
            "eval_wer_pct": round(float(entry["eval_wer"]), 4),
            "eval_loss": (
                round(float(entry["eval_loss"]), 6)
                if "eval_loss" in entry
                else None
            ),
        }
        for entry in trainer.state.log_history
        if "eval_wer" in entry
    ]
    (out_root / "validation_wer_history.json").write_text(
        json.dumps(val_history, indent=2) + "\n", encoding="utf-8"
    )

    best_val_wer = (
        round(float(trainer.state.best_metric), 4)
        if trainer.state.best_metric is not None
        else (min(h["eval_wer_pct"] for h in val_history) if val_history else None)
    )

    training_summary: dict[str, Any] = {
        "base_model_id": base_model_id,
        "best_model_dir": str(best_model_dir),
        "fine_tuning_mode": "lora" if eff_use_lora else "full",
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
        "train_clips": len(train_dataset),
        "val_clips": len(val_dataset),
        "splits": cfg.ami.splits.to_dict(),
        "hyperparameters": {
            **asdict(ft_cfg),
            "use_lora": eff_use_lora,
            "num_train_epochs": eff_epochs,
            "learning_rate": eff_lr,
            "per_device_train_batch_size": eff_bs,
            "gradient_accumulation_steps": eff_grad_accum,
            "effective_batch_size": effective_batch,
            "eval_steps": computed_eval_steps,
            "bf16_active": use_bf16,
            "fp16_active": use_fp16,
            "save_dtype": eff_save_dtype,
        },
        "training_metrics": {
            "train_runtime_sec": train_runtime_sec,
            "global_step": int(trainer.state.global_step),
            "train_loss": round(float(train_result.training_loss), 6),
            "best_val_wer_pct": best_val_wer,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
        },
        "validation_wer_history": val_history,
    }
    (out_root / "training_config.json").write_text(
        json.dumps(training_summary, indent=2) + "\n", encoding="utf-8"
    )
    (best_model_dir / "training_config.json").write_text(
        json.dumps(training_summary, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Fine-tuning complete in %.1fs | Best Val WER: %s%% | Saved to: %s",
        train_runtime_sec,
        best_val_wer,
        best_model_dir,
    )
    return training_summary
