"""Optional diarization (section 12).

Explicit fallback: without a configured diarizer, every segment gets the
UNVERIFIED label `speaker_1_unverified` - never a claim of single-speaker audio.
Speaker identity is never guessed. Ties/overlaps resolved by the documented
policy diarization.tie_policy.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .config import Config
from .postprocess import Segment


@dataclass
class DiarizationStatus:
    enabled: bool
    method: Optional[str]
    status: str                     # "off" | "ran" | "unavailable"
    label: Optional[str]
    notes: List[str]

    def to_json(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "method": self.method,
            "status": self.status,
            "label": self.label,
            "notes": self.notes,
        }


def apply_unverified(segments: Sequence[Segment], cfg: Config) -> None:
    label = str(cfg["diarization"].get("unverified_label") or "speaker_1_unverified")
    for s in segments:
        if s.speaker is None:
            s.speaker = label


def _assign_by_time(segments: Sequence[Segment], turns: List[Dict[str, Any]], tie_policy: str) -> None:
    """Assign speaker by max temporal overlap; ties per policy (documented)."""
    for seg in segments:
        best = None
        best_overlap = -1.0
        for t in turns:
            ov = max(0.0, min(seg.end, t["end"]) - max(seg.start, t["start"]))
            if ov > best_overlap + 1e-9:
                best, best_overlap = t, ov
            elif abs(ov - best_overlap) <= 1e-9 and ov > 0:
                if tie_policy == "first_overlap":
                    continue  # earlier turn (already chosen) wins
        if best is not None and best_overlap > 0:
            seg.speaker = best["speaker"]


def run_diarization(segments: List[Segment], audio_path: str, cfg: Config) -> DiarizationStatus:
    dc = cfg["diarization"]
    if not dc.get("enabled", False):
        apply_unverified(segments, cfg)
        return DiarizationStatus(
            enabled=False, method=None, status="off",
            label=str(dc.get("unverified_label")),
            notes=["دیاریزیشن خاموش است؛ برچسب «تأییدنشده» اعمال شد و ادعای تک‌گوینده بودن نداریم."],
        )
    if dc.get("method") != "pyannote":
        apply_unverified(segments, cfg)
        return DiarizationStatus(enabled=True, method=str(dc.get("method")), status="unavailable",
                                 label=str(dc.get("unverified_label")),
                                 notes=["روش دیاریزیشن پیکربندی‌شده پشتیبانی نمی‌شود."])
    if importlib.util.find_spec("pyannote.audio") is None:
        apply_unverified(segments, cfg)
        return DiarizationStatus(
            enabled=True, method="pyannote", status="unavailable",
            label=str(dc.get("unverified_label")),
            notes=["pyannote.audio نصب نیست (requirements-extras.txt، نیازمند توکن HF و قبول مجوز مدل)."],
        )
    token_env = str(dc.get("hf_token_env", "HF_TOKEN"))
    token = os.environ.get(token_env)
    if not token:
        apply_unverified(segments, cfg)
        return DiarizationStatus(
            enabled=True, method="pyannote", status="unavailable",
            label=str(dc.get("unverified_label")),
            notes=[f"متغیر محیطی {token_env} تنظیم نشده؛ دانلود مدل گیت‌شده ممکن نیست."],
        )
    try:  # pragma: no cover - heavy optional dependency
        from pyannote.audio import Pipeline

        pipeline = Pipeline.from_pretrained(str(dc.get("model")), use_auth_token=token)
        annotation = pipeline(audio_path)
        turns: List[Dict[str, Any]] = []
        for turn, _, label in annotation.itertracks(yield_label=True):
            turns.append({"start": float(turn.start), "end": float(turn.end), "speaker": f"{label}_unverified"})
        _assign_by_time(segments, turns, str(dc.get("tie_policy", "first_overlap")))
        for s in segments:
            if s.speaker is None:
                s.speaker = str(dc.get("unverified_label"))
        return DiarizationStatus(enabled=True, method="pyannote", status="ran",
                                 label=None, notes=["برچسب گوینده از pyannote؛ هویت واقعی حدس زده نشده است."])
    except Exception as e:  # pragma: no cover
        apply_unverified(segments, cfg)
        return DiarizationStatus(enabled=True, method="pyannote", status="unavailable",
                                 label=str(dc.get("unverified_label")),
                                 notes=[f"اجرای pyannote ناموفق: {type(e).__name__}"])
