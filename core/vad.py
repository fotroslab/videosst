"""VAD capability matrix and parameter validation (section 7, T2, T10).

No parameter is ever silently ignored. Each backend declares what it supports:
  native  - passed straight through to the backend decoder
  mapped  - implemented by this project with a documented equivalent mapping
  none    - rejected with a Persian error naming the config key
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .errors import MESSAGES_FA, BackendError, CoreError

VAD_PARAMS = ("threshold", "min_silence_duration_ms", "speech_pad_ms", "onset", "offset")

CAPABILITY_MATRIX: Dict[str, Dict[str, str]] = {
    # faster-whisper 1.2.1 (Silero VAD v5 based): VadOptions fields are
    # threshold, neg_threshold, min_speech_duration_ms, max_speech_duration_s,
    # min_silence_duration_ms, speech_pad_ms  -> no separate onset/offset.
    "faster-whisper": {
        "threshold": "native",
        "min_silence_duration_ms": "native",
        "speech_pad_ms": "native",
        "onset": "none",
        "offset": "none",
    },
    # transformers Whisper pipeline has no built-in VAD. This project applies an
    # documented energy VAD mapping (see VADMAPPING below) before decode.
    "transformers": {
        "threshold": "mapped",
        "min_silence_duration_ms": "mapped",
        "speech_pad_ms": "mapped",
        "onset": "none",
        "offset": "none",
    },
}

VADMAPPING: Dict[str, str] = {
    "transformers.threshold": (
        "نگاشت صریح: آستانه شناوری گفتار روی انرژی فریم‌ها نسبت به کف نویز؛ مقدار ۰..۱ به حاشیه "
        "0..18 dB نگاشت می‌شود (threshold × 18 dB بالای کف نویز)."
    ),
    "transformers.min_silence_duration_ms": (
        "نگاشت صریح: سکوت‌های کوتاه‌تر از این مقدار بین دو ناحیه گفتار، «گفتار» در نظر گرفته می‌شود "
        "(ادغام نواحی گفتار)."
    ),
    "transformers.speech_pad_ms": (
        "نگاشت صریح: هر ناحیه گفتار به اندازه این مقدار از دو طرف گسترش می‌یابد (با برش در مرزهای چانک)."
    ),
}


@dataclass
class ResolvedVad:
    backend: str
    native: Dict[str, Any] = field(default_factory=dict)          # for vad_parameters of the backend
    mapped: Dict[str, Any] = field(default_factory=dict)           # for our own energy gate
    notes: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "native_params": self.native,
            "mapped_params": self.mapped,
            "mapping_notes": self.notes,
        }


def validate_profile_vad(profile_name: str, profile: Dict[str, Any], backend: str) -> ResolvedVad:
    """Validate & resolve the VAD parameters of a profile for one backend."""
    if backend not in CAPABILITY_MATRIX:
        raise BackendError("backend_unknown", f"بک‌اند «{backend}» شناخته نمی‌شود.", "models.*.backend")
    vad = profile["vad"]
    if not vad.get("enabled", True):
        return ResolvedVad(backend=backend, notes=["VAD خاموش است (profiles.%s.vad.enabled=false)." % profile_name])
    caps = CAPABILITY_MATRIX[backend]
    resolved = ResolvedVad(backend=backend)
    for param in VAD_PARAMS:
        value = vad.get(param)
        if value is None:
            continue
        support = caps.get(param, "none")
        key = f"profiles.{profile_name}.vad.{param}"
        if support == "native":
            resolved.native[param] = value
        elif support == "mapped":
            resolved.mapped[param] = value
            resolved.notes.append(VADMAPPING.get(f"{backend}.{param}", f"{param}: mapped"))
        else:
            raise CoreError(
                "vad_param_unsupported",
                MESSAGES_FA["vad_param_unsupported"].format(param=key, backend=backend)
                + " مقدار onset/offset فقط برای بک‌اندهایی مثل pyannote/Silero مستقل معنا دارد؛"
                " این پیکربندی هرگز بی‌صدا نادیده گرفته نمی‌شود.",
                key,
            )
    # faster-whisper rejects unknown keys itself; we only forward known natives.
    if backend == "faster-whisper":
        allowed = {"threshold", "min_silence_duration_ms", "speech_pad_ms"}
        assert set(resolved.native) <= allowed
    return resolved


def energy_regions(speech_flags, frame_ms: float, min_silence_ms: float, pad_ms: float):
    """Energy-VAD mapping used by the transformers backend.

    Returns list of (start_s, end_s) speech regions after:
      - merging speech runs separated by < min_silence_ms,
      - padding each region by pad_ms (clamped at 0).
    """
    import numpy as np

    regions: List[List[int]] = []
    start = None
    for i, flag in enumerate(speech_flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            regions.append([start, i])
            start = None
    if start is not None:
        regions.append([start, len(speech_flags)])
    if not regions:
        return []

    max_gap_frames = int(min_silence_ms / frame_ms)
    merged: List[List[int]] = [regions[0]]
    for s, e in regions[1:]:
        if s - merged[-1][1] <= max_gap_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    pad_frames = int(round(pad_ms / frame_ms))
    n = len(speech_flags)
    out = []
    for s, e in merged:
        s2 = max(0, s - pad_frames)
        e2 = min(n, e + pad_frames)
        out.append((s2 * frame_ms / 1000.0, e2 * frame_ms / 1000.0))
    return out
