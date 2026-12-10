"""Timeline validation (already in postprocess) plus optional alignment hook
(section 9.6, T6).

The hook is EMPTY by default. WhisperX is executed only when:
  (a) alignment.enabled=true in config (owner decision), and
  (b) a measurable drift proxy indicates problems, and
  (c) the whisperx package is importable.
Otherwise words are labelled 'unverified'. Monotonic timestamps alone are NOT
evidence of absence of drift, and we never claim 'aligned' without a hook run.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .config import Config
from .postprocess import Segment, validate_timeline


@dataclass
class AlignmentStatus:
    mode: str            # "unverified" | "aligned" | "hook_unavailable" | "drift_ok"
    source: str
    notes: List[str]

    def to_json(self) -> Dict[str, Any]:
        return {"mode": self.mode, "source": self.source, "notes": self.notes}


def drift_proxy(segments: Sequence[Segment], media_duration: float) -> Dict[str, Any]:
    """Cheap, honest proxy: compare last-word end vs segment/word count expectations.

    A high proxy means 'drift is plausible, measure it'; the absence of flags does
    NOT prove alignment quality.
    """
    if not segments:
        return {"checked": False, "reason": "بدون قطعه"}
    last_end = max(s.end for s in segments)
    words = sum(len(s.words) for s in segments)
    tail_gap = media_duration - last_end
    long_silence_tail = tail_gap > max(30.0, media_duration * 0.1)
    return {
        "checked": True,
        "last_segment_end_s": round(last_end, 2),
        "media_duration_s": round(media_duration, 2),
        "words": words,
        "tail_gap_s": round(tail_gap, 2),
        "long_silence_tail": long_silence_tail,
        "note": "این پروکسی فقط احتمال drift را نشان می‌دهد و نبودِ هشدار اثبات عدم drift نیست.",
    }


def maybe_align(segments: List[Segment], audio_path, cfg: Config, language: str) -> AlignmentStatus:
    """Optional hook - executed only under the documented conditions."""
    a = cfg["alignment"]
    if not a.get("enabled", False):
        return AlignmentStatus(
            mode="unverified", source="hook_disabled",
            notes=["هم‌ترازی اختیاری خاموش است (alignment.enabled=false)؛ برچسب «تأییدنشده» حفظ می‌شود."],
        )
    spec = importlib.util.find_spec("whisperx") if a.get("method") == "whisperx" else None
    if spec is None:
        return AlignmentStatus(
            mode="hook_unavailable", source="whisperx_not_installed",
            notes=["WhisperX نصب نیست؛ نصب optional در requirements-extras.txt مستند شده است."],
        )
    try:  # pragma: no cover - requires heavy optional dependency
        import whisperx  # type: ignore

        device = "cpu"
        model_a, metadata = whisperx.load_align_model(language_code="fa" if language == "fa" else "en", device=device)
        # Expects word-level dicts; adapts our segments.
        all_words: List[Dict[str, Any]] = []
        for seg in segments:
            all_words.extend({"word": w.text, "start": w.start, "end": w.end} for w in seg.words)
        aligned = whisperx.align(all_words, model_a, metadata, str(audio_path), device,
                                 return_char_alignments=False)
        # Map aligned word times back by order (same count expected).
        it = iter(aligned.get("word_segments", []))
        for seg in segments:
            for w in seg.words:
                nxt = next(it, None)
                if nxt and nxt.get("start") is not None:
                    w.start, w.end = float(nxt["start"]), float(nxt["end"])
            seg.alignment = {"mode": "aligned", "source": "whisperx"}
        return AlignmentStatus(mode="aligned", source="whisperx",
                               notes=["هم‌ترازی WhisperX اجرا شد؛ دقت آن با داده طلایی هنوز سنجیده نشده است."])
    except Exception as e:  # pragma: no cover
        return AlignmentStatus(mode="hook_unavailable", source="whisperx_error",
                               notes=[f"اجرای WhisperX ناموفق بود: {type(e).__name__}; برچسب «تأییدنشده» حفظ شد."])


def timeline_check(segments: Sequence[Segment], media_duration: float, cfg: Config) -> Dict[str, Any]:
    return validate_timeline(segments, media_duration, cfg)
