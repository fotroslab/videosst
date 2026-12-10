"""Language sampling, file-level lock and code-switch ratio (section 13).

Reproducibility: all sample offsets are derived from config seed and recorded
in the JSON output, so a rerun with the same config yields identical samples.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config import Config

LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.\+\#@/]*")
PERSIAN_TOKEN_RE = re.compile(r"[\u0600-\u06FF]")

# Minimal, documented stopword lists are NOT used for detection. Detection
# labels come from the Whisper-family decoder (backend), never from heuristics
# on raw text. This module aggregates labels and computes ratio on transcripts.


@dataclass
class LanguageSample:
    offset_s: float
    duration_s: float
    label: Optional[str] = None
    score: Optional[float] = None

    def to_json(self) -> Dict[str, Any]:
        return {
            "offset": round(self.offset_s, 3),
            "duration": round(self.duration_s, 3),
            "label": self.label,
            "score": None if self.score is None else round(float(self.score), 4),
        }


@dataclass
class LanguagePlan:
    samples: List[LanguageSample]
    seed: Optional[int]
    policy: str

    def to_json(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "policy": self.policy,
            "samples": [s.to_json() for s in self.samples],
        }


def plan_samples(duration_s: float, cfg: Config) -> LanguagePlan:
    """Prefix sample + N reproducible random windows, clipped to media length."""
    lang = cfg["language"]
    win = float(lang["window_s"])
    n = int(lang["sample_windows"])
    prefix = min(float(lang["sample_prefix_s"]), max(0.5, duration_s))
    seed = lang.get("seed")
    samples: List[LanguageSample] = [LanguageSample(offset_s=0.0, duration_s=round(prefix, 3))]
    if duration_s > win + 1 and n > 0:
        rng = random.Random(seed)
        max_off = max(0.0, duration_s - win)
        offsets = sorted({round(rng.uniform(0.0, max_off), 2) for _ in range(n)})
        for off in offsets:
            samples.append(LanguageSample(offset_s=off, duration_s=round(win, 3)))
    return LanguagePlan(samples=samples, seed=seed, policy="prefix+seeded_uniform")


@dataclass
class LanguageDecision:
    mode: str
    detected: Optional[str]
    locked: Optional[str]
    confidence: float
    samples: List[LanguageSample]
    code_switch_ratio: Optional[float]
    ratio_method: str
    segmentation_mode: str
    segmentation_reason: str
    mixed: bool
    rationale: str
    warnings: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "detected": self.detected,
            "locked": self.locked,
            "confidence": round(self.confidence, 4),
            "samples": [s.to_json() for s in self.samples],
            "code_switch_ratio": None if self.code_switch_ratio is None else round(self.code_switch_ratio, 4),
            "ratio_method": self.ratio_method,
            "segmentation_mode": self.segmentation_mode,
            "segmentation_reason": self.segmentation_reason,
            "mixed": self.mixed,
            "rationale": self.rationale,
            "warnings": self.warnings,
        }


def decide(samples: Sequence[LanguageSample], cfg: Config, *, forced: Optional[str] = None,
           segmentation_mode: str = "auto",
           segmentation_reason: str = "مرز چانک بر پایه سکوت") -> LanguageDecision:
    """File-level lock policy.

    - forced fa/en: lock directly (mode recorded).
    - auto: aggregate labels. fa-share >= 0.5 -> fa (mixed counts toward fa);
      otherwise en. Margin < lock_margin -> confidence low but the lock still
      happens (documented default: fa wins ties because the file-level policy
      must always be defined; the rationale string states the ambiguity).
    """
    lang = cfg["language"]
    mode = str(forced or lang["mode"])
    labeled = [s for s in samples if s.label]
    warnings: List[str] = []

    if mode in ("fa", "en"):
        return LanguageDecision(
            mode=mode, detected=None, locked=mode, confidence=1.0,
            samples=list(samples), code_switch_ratio=None,
            ratio_method=_RATIO_METHOD, segmentation_mode=segmentation_mode,
            segmentation_reason=segmentation_reason, mixed=False,
            rationale="زبان به‌صورت دستی قفل شد (override).",
            warnings=[],
        )

    if not labeled:
        warnings.append("هیچ نمونه‌ای برچسب زبان نگرفت (فایل کوتاه/ساکت)؛ پیش‌فرض fa با اطمینان صفر.")
        return LanguageDecision(
            mode="auto", detected=None, locked="fa", confidence=0.0,
            samples=list(samples), code_switch_ratio=None, ratio_method=_RATIO_METHOD,
            segmentation_mode=segmentation_mode, segmentation_reason=segmentation_reason,
            mixed=False, rationale="شاهد کافی برای تشخیص زبان نبود؛ قفل محافظه‌کارانه fa.",
            warnings=warnings,
        )

    fa_scores = [float(s.score) if s.score is not None else 0.5 for s in labeled if s.label == "fa"]
    en_scores = [float(s.score) if s.score is not None else 0.5 for s in labeled if s.label == "en"]
    fa_n, en_n = len(fa_scores), len(en_scores)
    total = fa_n + en_n
    fa_share = fa_n / total if total else 0.0
    other_n = len(labeled) - total
    if other_n:
        warnings.append(f"{other_n} نمونه با زبان غیر fa/en برچسب خورد و در تصمیم نادیده گرفته شد.")
    confidence = round(abs(fa_share - 0.5) * 2, 4)
    mixed = 0 < fa_n and 0 < en_n and confidence < float(lang["lock_margin"])
    # File-level lock: persian-dominant OR mixed -> fa (documented default)
    if fa_share >= 0.5:
        locked = "fa"
    else:
        locked = "en"
    detected = "fa" if fa_share >= 0.5 else "en"
    rationale = (
        f"{fa_n} نمونه fa و {en_n} نمونه en؛ سهم فارسی {fa_share:.2f}؛ "
        f"قفل سطح فایل روی «{locked}» (سیاست: فارسی‌غالب یا مخلوط → fa، انگلیسی‌غالب → en)."
    )
    if mixed:
        warnings.append("فایل مخلوط فارسی/انگلیسی با اطمینان پایین تشخیص داده شد؛ پاس ثانویه قطعه‌محور مجاز است.")
    return LanguageDecision(
        mode="auto", detected=detected, locked=locked, confidence=confidence,
        samples=list(samples), code_switch_ratio=None, ratio_method=_RATIO_METHOD,
        segmentation_mode=segmentation_mode, segmentation_reason=segmentation_reason,
        mixed=mixed, rationale=rationale, warnings=warnings,
    )


_RATIO_METHOD = (
    "توکن‌محور روی words[] پس از رونویسی: شمارش توکن‌هایی که حداقل یک نویسه لاتین (A-Za-z) دارند "
    "تقسیم بر کل توکن‌های غیرعلائم؛ توکن با هر دو خط (کدسوییچ درون‌توکنی) لاتین شمرده می‌شود."
)


def code_switch_ratio(words_or_text: Sequence[Dict[str, Any]] | str) -> Optional[Dict[str, Any]]:
    """Compute latin-token share. Returns dict with numerator/denominator or unavailable."""
    def _keep(t: str) -> bool:
        return bool(t) and bool(re.search(r"[\w\u0600-\u06FF]", t, re.UNICODE))

    if isinstance(words_or_text, str):
        tokens = [t for t in re.split(r"\s+", words_or_text) if _keep(t)]
    else:
        tokens = [str(w.get("text") or w.get("raw") or "") for w in words_or_text]
        tokens = [t for t in tokens if _keep(t)]
    if not tokens:
        return None
    latin = sum(1 for t in tokens if LATIN_TOKEN_RE.search(t))
    persian = sum(1 for t in tokens if PERSIAN_TOKEN_RE.search(t))
    if persian == 0 and latin == 0:
        return None
    return {
        "numerator": latin,
        "denominator": len(tokens),
        "ratio": latin / len(tokens),
        "method": _RATIO_METHOD,
        "evidence": "کافی" if len(tokens) >= 20 else "شاهد کم (کمتر از ۲۰ توکن)",
    }


def adjust_mode(decision: LanguageDecision, *, segmentation_mode: str) -> LanguageDecision:
    decision.segmentation_mode = segmentation_mode
    return decision
