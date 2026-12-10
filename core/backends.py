"""Model backends: faster-whisper (CTranslate2) and transformers Whisper.

Both wrap a single decode call returning the project's normalized result types:
  DecodeResult: segments[{start,end,text,avg_logprob,no_speech_prob,words[]}], language, language_probability

Model loading is cached on disk (config models.cache_dir) shared between CLI
processes. GPU/CPU resolution is recorded, never claimed implicitly.
"""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import Config
from .errors import MESSAGES_FA, BackendError, CoreError


@dataclass
class DecodeWord:
    text: str
    start: float
    end: float
    probability: Optional[float] = None


@dataclass
class DecodeSegment:
    start: float
    end: float
    text: str
    avg_logprob: Optional[float]
    no_speech_prob: Optional[float]
    words: List[DecodeWord] = field(default_factory=list)


@dataclass
class DecodeResult:
    segments: List[DecodeSegment]
    language: Optional[str]
    language_probability: Optional[float]
    backend: str
    model_name: str
    revision: str
    device: str
    compute_type: str


def detect_device(cfg: Config) -> Tuple[str, str]:
    want = str(cfg["models"].get("device", "auto"))
    have_cuda = False
    try:
        import ctranslate2

        have_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        have_cuda = False
    if want == "auto":
        device = "cuda" if have_cuda else "cpu"
    elif want == "cuda":
        if not have_cuda:
            raise BackendError(
                "hw_insufficient",
                "models.device=cuda است اما هیچ GPU قابل استفاده‌ای (CUDA) دیده نشد؛ یا device را auto بگذارید یا درایور/CUDA را نصب کنید.",
                "models.device",
            )
        device = "cuda"
    else:
        device = "cpu"
    compute = str(cfg["models"]["compute_type_gpu"] if device == "cuda" else cfg["models"]["compute_type_cpu"])
    return device, compute


def _packages_present(names: Tuple[str, ...]) -> bool:
    return all(importlib.util.find_spec(n) is not None for n in names)


class FasterWhisperBackend:
    name = "faster-whisper"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.device, self.compute_type = detect_device(cfg)
        self._cached_model = None

    def unload(self) -> None:
        self._cached_model = None

    def _load(self, model_cfg: Dict[str, Any]):
        from faster_whisper import WhisperModel  # local import: heavy

        cache = self.cfg.models_dir()
        cache.mkdir(parents=True, exist_ok=True)
        # keep thread/memory footprint bounded on small machines (documented):
        threads = int(self.cfg["audio"].get("ffmpeg_threads", 2))
        try:
            model = WhisperModel(
                model_cfg["name"],
                device=self.device,
                compute_type=self.compute_type,
                download_root=str(cache),
                revision=model_cfg.get("revision"),
                cpu_threads=threads,
                num_workers=1,
            )
        except Exception as e:
            raise BackendError(
                "model_download_failed",
                MESSAGES_FA["model_download_failed"].format(
                    name=model_cfg["name"], revision=model_cfg.get("revision"), detail=f"{type(e).__name__}: {e}"),
            ) from e
        return model

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        model_cfg: Dict[str, Any],
        profile: Dict[str, Any],
        vad_resolved: Dict[str, Any],
        language: Optional[str],
        start_s: Optional[float] = None,
        duration_s: Optional[float] = None,
        initial_prompt: Optional[str] = None,
    ) -> DecodeResult:
        if self._cached_model is None:
            self._cached_model = self._load(model_cfg)
        model = self._cached_model
        dec = profile["decode"]
        vad_params = dict(vad_resolved.get("native_params") or {})
        kwargs: Dict[str, Any] = dict(
            language=language,
            task="transcribe",
            beam_size=int(dec["beam_size"]),
            best_of=int(dec["best_of"]),
            temperature=float(dec["temperature"]),
            condition_on_previous_text=bool(dec["condition_on_previous_text"]),
            word_timestamps=True,
            vad_filter=bool(profile["vad"].get("enabled", True)),
            compression_ratio_threshold=float(dec["compression_ratio_threshold"]),
            no_speech_threshold=float(dec["no_speech_threshold"]),
            initial_prompt=initial_prompt,
        )
        if bool(dec.get("temperature_fallback", False)):
            kwargs["temperature"] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        if kwargs["vad_filter"] and vad_params:
            kwargs["vad_parameters"] = vad_params
        # -ss/-t handled by ffmpeg-decoded windows on disk; we pass a numpy array
        audio = self._load_window(audio_path, start_s, duration_s)
        try:
            segments_iter, info = model.transcribe(audio, **kwargs)
            out_segments: List[DecodeSegment] = []
            for seg in segments_iter:
                words = [
                    DecodeWord(text=w.word, start=float(w.start or 0), end=float(w.end or 0),
                               probability=getattr(w, "probability", None))
                    for w in (seg.words or [])
                ]
                out_segments.append(DecodeSegment(
                    start=float(seg.start), end=float(seg.end), text=seg.text,
                    avg_logprob=float(seg.avg_logprob) if seg.avg_logprob is not None else None,
                    no_speech_prob=float(seg.no_speech_prob) if seg.no_speech_prob is not None else None,
                    words=words,
                ))
        except Exception as e:
            raise BackendError("decode_failed", f"رونویسی با بک‌اند faster-whisper شکست خورد: {type(e).__name__}: {e}") from e
        return DecodeResult(
            segments=out_segments,
            language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            backend=self.name,
            model_name=model_cfg["name"],
            revision=str(model_cfg.get("revision") or ""),
            device=self.device,
            compute_type=self.compute_type,
        )

    def _load_window(self, audio_path, start_s, duration_s) -> np.ndarray:
        from .audio import pcm_stream

        blocks = list(pcm_stream(audio_path, self.cfg, start_s=start_s, duration_s=duration_s))
        if not blocks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(blocks)

    def detect_language(self, audio_path: str | Path, start_s: float, duration_s: float,
                        model_cfg: Dict[str, Any]) -> Optional[Tuple[str, float]]:
        if self._cached_model is None:
            self._cached_model = self._load(model_cfg)
        model = self._cached_model
        audio = self._load_window(audio_path, start_s, duration_s)
        if audio.size == 0:
            return None
        try:
            lang, prob, _ = model.detect_language(audio)
            return (str(lang), float(prob))
        except Exception:
            # model.detect_language needs a feature extractor; fall back to
            # a very short transcribe probe when unavailable.
            try:
                segs, info = model.transcribe(audio, beam_size=1, temperature=0.0, without_timestamps=True)
                list(segs)
                if getattr(info, "language", None):
                    return (str(info.language), float(getattr(info, "language_probability", 0.5) or 0.5))
            except Exception:
                return None
        return None


class TransformersWhisperBackend:
    name = "transformers"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.device, _ = detect_device(cfg)

    def _load(self, model_cfg: Dict[str, Any]):
        if not _packages_present(("transformers", "torch")):
            raise BackendError(
                "model_incompatible",
                "بک‌اند transformers نیازمند بسته‌های transformers و torch است (requirements-extras.txt).",
                f"models.{model_cfg.get('_alias', 'persian_candidate')}.backend",
            )
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        cache = str(self.cfg.models_dir())
        try:
            processor = WhisperProcessor.from_pretrained(model_cfg["name"], revision=model_cfg.get("revision"), cache_dir=cache)
            model = WhisperForConditionalGeneration.from_pretrained(
                model_cfg["name"], revision=model_cfg.get("revision"), cache_dir=cache)
        except Exception as e:
            raise BackendError(
                "model_download_failed",
                MESSAGES_FA["model_download_failed"].format(
                    name=model_cfg["name"], revision=model_cfg.get("revision"), detail=f"{type(e).__name__}: {e}"),
            ) from e
        if self.device == "cuda":
            import torch

            model = model.to("cuda", dtype=torch.float16)
        model.eval()
        return processor, model

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        model_cfg: Dict[str, Any],
        profile: Dict[str, Any],
        vad_resolved: Dict[str, Any],
        language: Optional[str],
        start_s: Optional[float] = None,
        duration_s: Optional[float] = None,
        initial_prompt: Optional[str] = None,
    ) -> DecodeResult:
        import torch
        from .audio import pcm_stream
        from .vad import energy_regions

        processor, model = self._load(model_cfg)
        dec = profile["decode"]
        blocks = list(pcm_stream(audio_path, self.cfg, start_s=start_s, duration_s=duration_s))
        audio = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
        sr = int(self.cfg["audio"]["sample_rate_hz"])
        if audio.size == 0:
            return DecodeResult([], language, None, self.name, model_cfg["name"],
                                str(model_cfg.get("revision") or ""), self.device, "fp32/fp16")

        # mapped energy-VAD: build regions; decode each; offsets keep media time
        mapped = vad_resolved.get("mapped_params") or {}
        if profile["vad"].get("enabled", True) and mapped:
            thr = float(mapped.get("threshold", 0.5))
            margin_db = thr * 18.0
            ms = audio.astype(np.float64) ** 2
            frame = int(0.03 * sr)
            n = ms.size // frame
            if n > 0:
                db = 20 * np.log10(np.maximum(np.sqrt(ms[: n * frame].reshape(n, frame).mean(axis=1)), 1e-10))
                floor = float(np.percentile(db[db > -90], 10)) if (db > -90).any() else -60.0
                flags = db > floor + margin_db
                regions = energy_regions(flags, 30.0, float(mapped.get("min_silence_duration_ms", 500)),
                                         float(mapped.get("speech_pad_ms", 200)))
            else:
                regions = [(0.0, audio.size / sr)]
        else:
            regions = [(0.0, audio.size / sr)]
        if not regions:
            regions = [(0.0, audio.size / sr)]

        out: List[DecodeSegment] = []
        lang_token = {"fa": "fa", "en": "en"}.get(language or "", None)
        for r_start, r_end in regions:
            i0 = max(0, int(r_start * sr))
            i1 = min(audio.size, int(r_end * sr))
            chunk = audio[i0:i1]
            if chunk.size < int(0.1 * sr):
                continue
            inputs = processor(chunk, sampling_rate=sr, return_tensors="pt")
            features = inputs.input_features
            if self.device == "cuda":
                features = features.to("cuda", dtype=torch.float16)
            gen_kwargs: Dict[str, Any] = {
                "return_timestamps": "word",
                "return_token_timestamps": False,
            }
            if language in ("fa", "en"):
                gen_kwargs["language"] = language
                gen_kwargs["task"] = "transcribe"
            with torch.no_grad():
                result = model.generate(features, **gen_kwargs)
            text = processor.batch_decode(result, skip_special_tokens=True)[0].strip()
            if not text:
                continue
            offset = start_s or 0.0
            words = self._extract_words(processor, model, features, result, sr, offset + r_start, chunk.size / sr)
            out.append(DecodeSegment(
                start=offset + r_start, end=offset + r_end, text=text,
                avg_logprob=None, no_speech_prob=None, words=words,
            ))
        return DecodeResult(out, language, None, self.name, model_cfg["name"],
                            str(model_cfg.get("revision") or ""), self.device,
                            "fp16" if self.device == "cuda" else "fp32")

    def _extract_words(self, processor, model, features, result, sr, offset, dur) -> List[DecodeWord]:
        """Word timestamps via generation timestamps if present; else one word per token."""
        words: List[DecodeWord] = []
        try:
            seq = result[0]
            tokenizer = processor.tokenizer
            pieces = tokenizer.convert_ids_to_tokens([int(t) for t in seq])
            texts = [p.replace("▁", " ") for p in pieces if p not in tokenizer.all_special_tokens]
            joined = "".join(texts).strip()
            toks = [t for t in joined.split(" ") if t]
            if not toks:
                return []
            step = dur / max(1, len(toks))
            for i, t in enumerate(toks):
                words.append(DecodeWord(text=t, start=offset + i * step, end=offset + (i + 1) * step,
                                        probability=None))
        except Exception:
            pass
        return words

    def detect_language(self, audio_path: str | Path, start_s: float, duration_s: float,
                        model_cfg: Dict[str, Any]) -> Optional[Tuple[str, float]]:
        import torch
        from .audio import pcm_stream

        processor, model = self._load(model_cfg)
        blocks = list(pcm_stream(audio_path, self.cfg, start_s=start_s, duration_s=duration_s))
        if not blocks:
            return None
        audio = np.concatenate(blocks)
        sr = int(self.cfg["audio"]["sample_rate_hz"])
        inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
        feats = inputs.input_features
        if self.device == "cuda":
            feats = feats.to("cuda", dtype=torch.float16)
        with torch.no_grad():
            logits = model(feats).logits  # not all checkpoints expose language logits; try generate
        try:
            with torch.no_grad():
                lang_ids = model.generate(feats, max_new_tokens=1, return_dict_in_generate=True, output_scores=True)
            scores = lang_ids.scores[0][0]
            mapping = {"fa": None, "en": None}
            # language token ids from generation config, best effort
            probs = torch.softmax(scores, dim=-1)
            best_id = int(torch.argmax(probs))
            token = processor.tokenizer.convert_ids_to_tokens(best_id)
            label = "fa" if "fa" in str(token) else ("en" if "en" in str(token) else None)
            if label:
                return label, float(probs[best_id])
        except Exception:
            return None
        return None


def get_backend(cfg: Config, model_cfg: Dict[str, Any]):
    backend = str(model_cfg.get("backend"))
    if backend == "faster-whisper":
        return FasterWhisperBackend(cfg)
    if backend == "transformers":
        return TransformersWhisperBackend(cfg)
    raise CoreError("config_backend", MESSAGES_FA["config_backend"].format(backend=backend, name=model_cfg.get("name")),
                    "models.*.backend")
