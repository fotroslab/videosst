"""Code-switch handling (section 13.3-13.4, T5).

Policy:
- the file-level language lock stays fixed;
- latin terms are preserved verbatim (never auto-translated);
- a segment is flagged as needing review when the decoder output is suspiciously
  mixed (both scripts) yet the whole-file lock is confident single-language;
- no per-token language guessing is presented as fact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from .config import Config
from .language import PERSIAN_TOKEN_RE, LATIN_TOKEN_RE

_WORD_SPLIT = re.compile(r"\s+")


def tokenize(text: str) -> List[str]:
    toks = [t for t in _WORD_SPLIT.split(text or "") if t.strip()]
    return [t for t in toks if re.search(r"[A-Za-z\u0600-\u06FF0-9]", t)]


@dataclass
class SegmentLanguageInfo:
    index: int
    start: float
    end: float
    persian_tokens: int
    latin_tokens: int
    other_tokens: int
    mixed: bool
    reason: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "index": self.index, "start": round(self.start, 3), "end": round(self.end, 3),
            "persian_tokens": self.persian_tokens, "latin_tokens": self.latin_tokens,
            "mixed": self.mixed, "reason": self.reason,
        }


def segment_language_probes(segments: Sequence[Dict[str, Any]], locked: str,
                            cfg: Config) -> List[SegmentLanguageInfo]:
    """Flag segments whose script mixture contradicts the locked language.

    This is a *review flag*, not a language claim: provenance is recorded and
    the decision is left to the reviewer.
    """
    out: List[SegmentLanguageInfo] = []
    secondary = bool(cfg["language"].get("mixed_secondary_pass", True))
    for i, seg in enumerate(segments):
        toks = tokenize(str(seg.get("text", "")))
        if not toks:
            continue
        p = sum(1 for t in toks if PERSIAN_TOKEN_RE.search(t))
        l = sum(1 for t in toks if LATIN_TOKEN_RE.search(t))
        o = len(toks) - p - l
        mixed = (p > 0 and l > 0)
        reason = ""
        if mixed and len(toks) >= 4:
            if locked == "fa" and p / max(1, len(toks)) < 0.5:
                reason = "غلبه لاتین در قطعه با قفل fa — نیازمند بازبینی"
            elif locked == "en" and l / max(1, len(toks)) < 0.5:
                reason = "غلبه فارسی در قطعه با قفل en — نیازمند بازبینی"
            else:
                reason = "مخلوط فارسی/انگلیسی در قطعه — اصطلاحات لاتین حفظ شدند"
        out.append(SegmentLanguageInfo(i, float(seg.get("start", 0)), float(seg.get("end", 0)),
                                        p, l, o, mixed, reason if secondary or not reason else reason))
    return out


def review_reasons(probes: Sequence[SegmentLanguageInfo]) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    for p in probes:
        if p.reason:
            out.setdefault(p.index, []).append(p.reason)
    return out
