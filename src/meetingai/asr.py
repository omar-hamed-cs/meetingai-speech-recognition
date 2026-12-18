"""Whisper ASR engine (baseline, fine-tuned, multilingual Sec. 8) and boundary dedup."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any, Protocol, Sequence

import numpy as np

from meetingai.config import ASRConfig
from meetingai.schemas import ModelMode, TimeSegment

logger = logging.getLogger(__name__)

# Complete ISO-639-1 -> human-readable name mapping for Whisper's 99 supported languages
WHISPER_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "ko": "Korean",
    "fr": "French",
    "ja": "Japanese",
    "pt": "Portuguese",
    "tr": "Turkish",
    "pl": "Polish",
    "ca": "Catalan",
    "nl": "Dutch",
    "ar": "Arabic",
    "sv": "Swedish",
    "it": "Italian",
    "id": "Indonesian",
    "hi": "Hindi",
    "fi": "Finnish",
    "vi": "Vietnamese",
    "he": "Hebrew",
    "uk": "Ukrainian",
    "el": "Greek",
    "ms": "Malay",
    "cs": "Czech",
    "ro": "Romanian",
    "da": "Danish",
    "hu": "Hungarian",
    "ta": "Tamil",
    "no": "Norwegian",
    "th": "Thai",
    "ur": "Urdu",
    "hr": "Croatian",
    "bg": "Bulgarian",
    "lt": "Lithuanian",
    "la": "Latin",
    "mi": "Maori",
    "ml": "Malayalam",
    "cy": "Welsh",
    "sk": "Slovak",
    "te": "Telugu",
    "fa": "Persian",
    "lv": "Latvian",
    "bn": "Bengali",
    "sr": "Serbian",
    "az": "Azerbaijani",
    "sl": "Slovenian",
    "kn": "Kannada",
    "et": "Estonian",
    "mk": "Macedonian",
    "br": "Breton",
    "eu": "Basque",
    "is": "Icelandic",
    "hy": "Armenian",
    "ne": "Nepali",
    "mn": "Mongolian",
    "bs": "Bosnian",
    "kk": "Kazakh",
    "sq": "Albanian",
    "sw": "Swahili",
    "gl": "Galician",
    "mr": "Marathi",
    "pa": "Punjabi",
    "si": "Sinhala",
    "km": "Khmer",
    "sn": "Shona",
    "yo": "Yoruba",
    "so": "Somali",
    "af": "Afrikaans",
    "oc": "Occitan",
    "ka": "Georgian",
    "be": "Belarusian",
    "tg": "Tajik",
    "sd": "Sindhi",
    "gu": "Gujarati",
    "am": "Amharic",
    "yi": "Yiddish",
    "lo": "Lao",
    "uz": "Uzbek",
    "fo": "Faroese",
    "ht": "Haitian Creole",
    "ps": "Pashto",
    "tk": "Turkmen",
    "nn": "Nynorsk",
    "mt": "Maltese",
    "sa": "Sanskrit",
    "lb": "Luxembourgish",
    "my": "Myanmar",
    "bo": "Tibetan",
    "tl": "Tagalog",
    "mg": "Malagasy",
    "as": "Assamese",
    "tt": "Tatar",
    "haw": "Hawaiian",
    "ln": "Lingala",
    "ha": "Hausa",
    "ba": "Bashkir",
    "jw": "Javanese",
    "su": "Sundanese",
    "yue": "Cantonese",
}

_EDGE_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$", flags=re.UNICODE)
_LANG_TOKEN_RE = re.compile(r"^<\|([a-z]{2,3})\|>$")


def language_name_from_code(iso_code: str) -> str:
    """Resolve an ISO language code (e.g. 'ar') to a display name ('Arabic')."""
    code = iso_code.strip().lower()
    return WHISPER_LANGUAGE_NAMES.get(code, code.upper())


@dataclass
class ASRChunkResult:
    """Transcribed speech chunk mapped to meeting-level timestamps."""

    start: float
    end: float
    text: str
    language: str = "en"
    language_name: str = "English"
    language_confidence: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class ASRBackend(Protocol):
    """Protocol implemented by WhisperASR and lightweight offline test doubles."""

    model_mode: ModelMode
    model_id: str

    def transcribe_segments(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: Sequence[TimeSegment],
    ) -> list[ASRChunkResult]: ...


def _normalize_token(token: str) -> str:
    return _EDGE_PUNCT_RE.sub("", token.lower())


def remove_boundary_duplicates(
    chunks: Sequence[ASRChunkResult],
    max_ngram: int = 8,
    overlap_grace_sec: float = 0.05,
) -> list[ASRChunkResult]:
    """Remove repeated suffix/prefix n-grams across consecutive chunk boundaries.

    When chunks overlap in time (e.g. forced split with 0.4s overlap), even a single
    repeated boundary word (`min_n = 1`) is trimmed. When chunks are non-overlapping,
    at least 2 consecutive matching words (`min_n = 2`) are required so natural
    repeated single-word backchannels are preserved.
    """
    non_empty = [c for c in chunks if c.text and c.text.strip()]
    if len(non_empty) <= 1:
        return [
            ASRChunkResult(
                start=c.start,
                end=c.end,
                text=c.text.strip(),
                language=c.language,
                language_name=c.language_name,
                language_confidence=c.language_confidence,
            )
            for c in non_empty
        ]

    cleaned: list[ASRChunkResult] = [
        ASRChunkResult(
            start=non_empty[0].start,
            end=non_empty[0].end,
            text=non_empty[0].text.strip(),
            language=non_empty[0].language,
            language_name=non_empty[0].language_name,
            language_confidence=non_empty[0].language_confidence,
        )
    ]

    for curr in non_empty[1:]:
        prev = cleaned[-1]
        prev_tokens = prev.text.split()
        curr_tokens = curr.text.strip().split()
        if not curr_tokens:
            continue

        prev_norm = [_normalize_token(t) for t in prev_tokens]
        curr_norm = [_normalize_token(t) for t in curr_tokens]

        overlaps_in_time = curr.start <= prev.end + overlap_grace_sec
        min_n = 1 if overlaps_in_time else 2
        upper_n = min(max_ngram, len(prev_norm), len(curr_norm))

        matched_n = 0
        for n in range(upper_n, min_n - 1, -1):
            suffix = prev_norm[-n:]
            prefix = curr_norm[:n]
            if all(suffix) and suffix == prefix:
                matched_n = n
                break

        if matched_n > 0:
            remaining = curr_tokens[matched_n:]
            if not remaining:
                # Entire chunk duplicated trailing boundary of previous chunk
                cleaned[-1] = ASRChunkResult(
                    start=prev.start,
                    end=max(prev.end, curr.end),
                    text=prev.text,
                    language=prev.language,
                    language_name=prev.language_name,
                    language_confidence=prev.language_confidence,
                )
                continue

            removed_frac = matched_n / float(len(curr_tokens))
            prop_start = curr.start + removed_frac * max(0.0, curr.end - curr.start)
            if curr.start < prev.end:
                new_start = min(curr.end, max(prev.end, prop_start))
            else:
                new_start = min(curr.end, prop_start)

            cleaned.append(
                ASRChunkResult(
                    start=new_start,
                    end=curr.end,
                    text=" ".join(remaining),
                    language=curr.language,
                    language_name=curr.language_name,
                    language_confidence=curr.language_confidence,
                )
            )
        else:
            cleaned.append(
                ASRChunkResult(
                    start=curr.start,
                    end=curr.end,
                    text=" ".join(curr_tokens),
                    language=curr.language,
                    language_name=curr.language_name,
                    language_confidence=curr.language_confidence,
                )
            )

    return cleaned


def select_chunk_language(
    detected_iso: str,
    confidence: float,
    chunk_duration_sec: float,
    previous_high_conf_lang: str | None,
    min_confidence: float = 0.5,
    short_chunk_sec: float = 1.0,
) -> tuple[str, str | None]:
    """Apply short-chunk low-confidence fallback while preserving 100% auto detection.

    Returns:
        `(chosen_iso, updated_previous_high_conf_lang)`
    """
    if (
        chunk_duration_sec < short_chunk_sec
        and confidence < min_confidence
        and previous_high_conf_lang is not None
    ):
        return previous_high_conf_lang, previous_high_conf_lang

    updated_prev = (
        detected_iso if confidence >= min_confidence else previous_high_conf_lang
    )
    return detected_iso, updated_prev


def _select_device_and_dtype(device: str | None = None) -> tuple[str, Any]:
    import torch

    if device:
        chosen = device
    elif torch.cuda.is_available():
        chosen = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        chosen = "mps"
    else:
        chosen = "cpu"

    if chosen == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        # Keep fp32 on CPU and Apple MPS for numerical stability in Whisper decoding
        dtype = torch.float32
    return chosen, dtype


class WhisperASR:
    """Lazy-loaded Whisper ASR supporting baseline, fine-tuned, and multilingual modes."""

    def __init__(
        self,
        model_mode: ModelMode = "baseline",
        config: ASRConfig | None = None,
        finetuned_checkpoint: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or ASRConfig()
        self.model_mode: ModelMode = model_mode
        self._requested_device = device

        if model_mode == "baseline":
            self.model_id = self.config.baseline_model_id
        elif model_mode == "multilingual":
            self.model_id = self.config.multilingual_model_id
        elif model_mode == "finetuned":
            ckpt = finetuned_checkpoint or self.config.finetuned_checkpoint
            if not ckpt:
                raise ValueError(
                    "finetuned_checkpoint must be provided when model_mode='finetuned'."
                )
            self.model_id = str(ckpt)
        else:
            raise ValueError(f"Unsupported model_mode: {model_mode!r}")

        self._processor: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._dtype: Any = None
        self._lang_id_to_iso: dict[int, str] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        """Lazy-load Whisper processor and model weights on first use."""
        if self.is_loaded:
            return

        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device, dtype = _select_device_and_dtype(self._requested_device)
        logger.info(
            "Loading WhisperASR (%s) from '%s' on %s (%s)...",
            self.model_mode,
            self.model_id,
            device,
            dtype,
        )

        # Support both full fine-tuned checkpoints and PEFT LoRA adapter directories
        ckpt_path = Path(self.model_id)
        is_lora_dir = ckpt_path.is_dir() and (ckpt_path / "adapter_config.json").is_file()

        if is_lora_dir:
            from peft import PeftConfig, PeftModel

            peft_cfg = PeftConfig.from_pretrained(self.model_id)
            base_id = peft_cfg.base_model_name_or_path or self.config.baseline_model_id
            processor_src = (
                self.model_id
                if (ckpt_path / "preprocessor_config.json").is_file()
                else base_id
            )
            self._processor = WhisperProcessor.from_pretrained(processor_src)
            base_model = WhisperForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=dtype
            )
            self._model = PeftModel.from_pretrained(base_model, self.model_id)
            self._model = self._model.merge_and_unload()
        else:
            try:
                self._processor = WhisperProcessor.from_pretrained(self.model_id)
            except Exception:  # noqa: BLE001
                fallback_id = (
                    self.config.multilingual_model_id
                    if self.model_mode == "multilingual"
                    else self.config.baseline_model_id
                )
                logger.warning(
                    "Processor files not found in '%s'; falling back to '%s'.",
                    self.model_id,
                    fallback_id,
                )
                self._processor = WhisperProcessor.from_pretrained(fallback_id)

            self._model = WhisperForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=dtype
            )

        self._model.to(device)
        self._model.eval()
        self._device = device
        self._dtype = dtype

        if self.model_mode == "multilingual":
            self._lang_id_to_iso = self._build_language_token_map()

    def _build_language_token_map(self) -> dict[int, str]:
        """Extract `{token_id: iso_code}` for Whisper's language tokens."""
        mapping: dict[int, str] = {}
        gen_cfg = getattr(self._model, "generation_config", None)
        lang_to_id = getattr(gen_cfg, "lang_to_id", None) if gen_cfg is not None else None

        if isinstance(lang_to_id, dict) and lang_to_id:
            for tok_str, tok_id in lang_to_id.items():
                match = _LANG_TOKEN_RE.match(tok_str)
                if match:
                    mapping[int(tok_id)] = match.group(1)

        if not mapping:
            vocab = self._processor.tokenizer.get_vocab()
            for tok_str, tok_id in vocab.items():
                match = _LANG_TOKEN_RE.match(tok_str)
                if match and match.group(1) in WHISPER_LANGUAGE_NAMES:
                    mapping[int(tok_id)] = match.group(1)

        if not mapping:
            raise RuntimeError(
                f"Could not resolve Whisper language tokens for multilingual model '{self.model_id}'."
            )
        return mapping

    def _detect_language_from_encoder(
        self,
        encoder_outputs: Any,
    ) -> tuple[str, float]:
        """Run 1 decoder step with <|startoftranscript|> to score all Whisper language tokens."""
        import torch

        sot_id = int(self._model.config.decoder_start_token_id)
        decoder_input_ids = torch.tensor(
            [[sot_id]], dtype=torch.long, device=self._device
        )

        with torch.no_grad():
            outputs = self._model(
                encoder_outputs=encoder_outputs,
                decoder_input_ids=decoder_input_ids,
                use_cache=False,
            )
            logits = outputs.logits[0, -1, :].float()

        lang_token_ids = list(self._lang_id_to_iso.keys())
        lang_logits = logits[lang_token_ids]
        probs = torch.softmax(lang_logits, dim=-1)
        best_pos = int(torch.argmax(probs).item())
        best_token_id = lang_token_ids[best_pos]
        best_prob = float(probs[best_pos].item())
        return self._lang_id_to_iso[best_token_id], best_prob

    def _slice_chunk(
        self,
        samples: np.ndarray,
        sample_rate: int,
        seg: TimeSegment,
    ) -> np.ndarray:
        start_idx = max(0, int(round(seg.start * sample_rate)))
        end_idx = min(samples.size, int(round(seg.end * sample_rate)))
        if end_idx <= start_idx:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(samples[start_idx:end_idx], dtype=np.float32)

    def _transcribe_english_chunks(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: Sequence[TimeSegment],
        batch_size: int | None = None,
    ) -> list[ASRChunkResult]:
        import torch

        if batch_size is None:
            batch_size = 8 if self._device == "cuda" else 1

        valid_pairs: list[tuple[TimeSegment, np.ndarray]] = []
        for seg in segments:
            chunk = self._slice_chunk(samples, sample_rate, seg)
            if chunk.size > 0:
                valid_pairs.append((seg, chunk))

        results: list[ASRChunkResult] = []
        for i in range(0, len(valid_pairs), max(1, batch_size)):
            batch = valid_pairs[i : i + max(1, batch_size)]
            audio_list = [arr for _, arr in batch]
            inputs = self._processor(
                audio_list,
                sampling_rate=sample_rate,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(
                device=self._device, dtype=self._dtype
            )

            with torch.no_grad():
                pred_ids = self._model.generate(
                    input_features=input_features,
                    num_beams=self.config.beam_size,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                    return_timestamps=False,
                )

            texts = self._processor.batch_decode(pred_ids, skip_special_tokens=True)
            for (seg, _), text in zip(batch, texts):
                cleaned_text = text.strip()
                if cleaned_text:
                    results.append(
                        ASRChunkResult(
                            start=seg.start,
                            end=seg.end,
                            text=cleaned_text,
                            language="en",
                            language_name="English",
                            language_confidence=None,
                        )
                    )
        return results

    def _transcribe_multilingual_chunks(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: Sequence[TimeSegment],
    ) -> list[ASRChunkResult]:
        import torch

        results: list[ASRChunkResult] = []
        prev_high_conf_lang: str | None = None
        encoder = self._model.get_encoder()

        for seg in segments:
            chunk = self._slice_chunk(samples, sample_rate, seg)
            if chunk.size == 0:
                continue

            inputs = self._processor(
                chunk,
                sampling_rate=sample_rate,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(
                device=self._device, dtype=self._dtype
            )

            with torch.no_grad():
                encoder_outputs = encoder(input_features)
                raw_iso, confidence = self._detect_language_from_encoder(encoder_outputs)
                chosen_iso, prev_high_conf_lang = select_chunk_language(
                    detected_iso=raw_iso,
                    confidence=confidence,
                    chunk_duration_sec=seg.duration,
                    previous_high_conf_lang=prev_high_conf_lang,
                    min_confidence=self.config.multilingual_min_confidence,
                    short_chunk_sec=self.config.multilingual_short_chunk_sec,
                )
                pred_ids = self._model.generate(
                    encoder_outputs=encoder_outputs,
                    language=chosen_iso,
                    task="transcribe",
                    num_beams=self.config.beam_size,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                    return_timestamps=False,
                )

            text = self._processor.batch_decode(
                pred_ids, skip_special_tokens=True
            )[0].strip()
            if text:
                results.append(
                    ASRChunkResult(
                        start=seg.start,
                        end=seg.end,
                        text=text,
                        language=chosen_iso,
                        language_name=language_name_from_code(chosen_iso),
                        language_confidence=confidence,
                    )
                )

        return results

    def transcribe_segments(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: Sequence[TimeSegment],
    ) -> list[ASRChunkResult]:
        """Transcribe VAD segments, map to meeting timestamps, and deduplicate boundaries."""
        if not segments:
            return []

        self.load()
        if self.model_mode == "multilingual":
            raw_chunks = self._transcribe_multilingual_chunks(
                samples, sample_rate, segments
            )
        else:
            raw_chunks = self._transcribe_english_chunks(
                samples, sample_rate, segments
            )

        return remove_boundary_duplicates(
            raw_chunks,
            max_ngram=self.config.dedup_max_ngram,
        )
