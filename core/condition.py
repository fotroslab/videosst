"""Acoustic condition classification with auditable JSON output (section 5).

Two-phase:
  phase "provisional": energy/signal-only signals (before any decoding);
  phase "final":       adds speech-rate signal from the pilot transcription.

Only claims that the measured signals justify are made. SNR is null unless a
valid non-speech reference (>= 1 s) exists. Diarization/overlap signals are
reported as unavailable unless a diarizer is configured and ran.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .audio import AudioScan
from .config import Config

PROFILES = ("clean_slow", "clean_fast", "noisy", "unknown")


@dataclass
class ConditionResult:
    phase: str
    profile: str
    confidence: float
    signals: Dict[str, Any]
    missing: List[str]
    method: str
    rationale: str
    provisional: bool
    warnings: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "profile": self.profile,
            "confidence": round(self.confidence, 4),
            "signals": self.signals,
            "missing": self.missing,
            "method": self.method,
            "rationale": self.rationale,
            "provisional": self.provisional,
            "warnings": self.warnings,
        }


def _score_clean(noise_floor_db: Optional[float], clip_fraction: float,
                 duration_h: float, cfg: Config) -> Dict[str, float]:
    c = cfg["classification"]
    if noise_floor_db is None:
        return {}
    nf, quiet, noisy = noise_floor_db, float(c["quiet_noisefloor_dbfs"]), float(c["noisy_noisefloor_dbfs"])
    span = noisy - quiet  # e.g. -38 - (-55) = 17 dB
    clean_score = _clamp((noisy - nf) / span)             # -55 -> 1.0 ; -38 -> 0.0
    clip_penalty = 0.5 if clip_fraction > 0.01 else 0.0
    return {"clean": clean_score * (1 - clip_penalty), "noisy": 1 - clean_score}


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def classify_provisional(scan: AudioScan, cfg: Config, *, duration_s: Optional[float] = None,
                         diarization_available: bool = False) -> ConditionResult:
    c = cfg["classification"]
    dur = float(duration_s if duration_s is not None else scan.duration_s)
    fd = scan.frame_db
    p10 = float(np.percentile(fd, 10)) if fd.size else None
    p50 = float(np.percentile(fd, 50)) if fd.size else None
    p90 = float(np.percentile(fd, 90)) if fd.size else None
    speech_ratio = float(scan.speech_flags.mean()) if scan.speech_flags.size else 0.0

    signals: Dict[str, Any] = {
        "rms_dbfs_p10": _r(p10),
        "rms_dbfs_p50": _r(p50),
        "rms_dbfs_p90": _r(p90),
        "noise_floor_db": _r(scan.noise_floor_db),
        "speech_frame_ratio": _r(speech_ratio),
        "longest_silence_s": round(scan.longest_silence_s, 2),
        "clip_fraction": round(scan.clip_fraction, 6),
        "peak_dbfs": _r(scan.peak_db),
        "duration_s": round(dur, 2),
        "snr_db": None,
        "speech_rate_wps": None,
        "speaker_changes": None,
        "overlap_detected": None,
    }
    missing: List[str] = []
    if scan.longest_silence_s < 1.0:
        missing.append("snr_db: مرجع «بدون گفتار» معتبر (حداقل ۱ ثانیه) پیدا نشد → نامطمئن")
    else:
        # crude estimate only when a genuine non-speech reference exists
        ref = float(np.percentile(fd[~scan.speech_flags], 10)) if (~scan.speech_flags).sum() >= 5 else None
        if ref is not None and p50 is not None:
            signals["snr_db"] = _r(p50 - ref)
    missing.append("speech_rate_wps: نیازمند رونویسی پایلوت (فاز نهایی)")
    if not diarization_available:
        missing.append("speaker_changes: دیاریزیشن در دسترس نیست")
        missing.append("overlap_detected: تشخیص هم‌پوشانی در دسترس نیست")

    scores = _score_clean(scan.noise_floor_db, scan.clip_fraction, dur / 3600.0, cfg)
    warnings: List[str] = []
    profile, confidence = _decide(scores, speech_ratio, float(c["confidence_min_margin"]), warnings, cfg)

    rationale = (
        f"کف نویز {signals['noise_floor_db']} dBFS؛ آستانه‌های clean<{c['quiet_noisefloor_dbfs']} "
        f"و noisy>{c['noisy_noisefloor_dbfs']}; نسبت فریم گفتار {signals['speech_frame_ratio']}"
    )
    if signals["snr_db"] is not None:
        rationale += f"؛ SNR تقریبی {signals['snr_db']} dB"
    return ConditionResult(
        phase="provisional",
        profile=profile,
        confidence=confidence,
        signals=signals,
        missing=missing,
        method="energy_energy_percentiles+noise_floor",
        rationale=rationale,
        provisional=True,
        warnings=warnings,
    )


def refine_with_pilot(provisional: ConditionResult, cfg: Config, *, speech_rate_wps: Optional[float],
                      speech_ratio: Optional[float] = None) -> ConditionResult:
    """Final classification: re-run the decision adding the pilot speech-rate signal."""
    c = cfg["classification"]
    signals = dict(provisional.signals)
    missing = [m for m in provisional.missing if not m.startswith("speech_rate_wps")]
    if speech_rate_wps is None:
        missing.append("speech_rate_wps: از پایلوت به‌دست نیامد")
    signals["speech_rate_wps"] = _r(speech_rate_wps)
    if speech_ratio is not None:
        signals["speech_frame_ratio"] = _r(speech_ratio)

    base = {provisional.profile: provisional.confidence}
    scores: Dict[str, float] = {}
    # Re-derive clean/noisy scores from recorded signals (transparent formula)
    nf = signals.get("noise_floor_db")
    if nf is not None:
        span = float(c["noisy_noisefloor_dbfs"]) - float(c["quiet_noisefloor_dbfs"])
        clean = _clamp((float(c["noisy_noisefloor_dbfs"]) - nf) / span)
        clip_pen = 0.5 if (signals.get("clip_fraction") or 0) > 0.01 else 0.0
        scores["clean"] = clean * (1 - clip_pen)
        scores["noisy"] = 1 - clean

    warnings: List[str] = list(provisional.warnings)
    profile, confidence = _decide(scores, signals.get("speech_frame_ratio") or 0.0,
                                  float(c["confidence_min_margin"]), warnings, cfg,
                                  speech_rate_wps=speech_rate_wps)
    rationale = provisional.rationale
    if profile != provisional.profile:
        rationale += f"؛ تغییر پروفایل در فاز نهایی: {provisional.profile} → {profile}"
    return ConditionResult(
        phase="final",
        profile=profile,
        confidence=confidence,
        signals=signals,
        missing=missing,
        method="energy_percentiles+pilot_speech_rate",
        rationale=rationale,
        provisional=False,
        warnings=warnings,
    )


def _decide(scores: Dict[str, float], speech_ratio: float, min_margin: float,
            warnings: List[str], cfg: Config, speech_rate_wps: Optional[float] = None):
    """Turn clean/noisy scores into a profile (+confidence) with auditable rules."""
    if not scores:
        warnings.append("سیگنال کافی برای طبقه‌بندی نبود؛ پروفایل unknown انتخاب شد.")
        return "unknown", 0.0
    clean = scores.get("clean", 0.0)
    noisy = scores.get("noisy", 0.0)
    margin = abs(clean - noisy)
    if margin < min_margin:
        warnings.append(
            f"حاشیه امتیاز ({margin:.2f}) کمتر از حد لازم ({min_margin}) است؛ پروفایل unknown با پردازش محافظه‌کارانه.")
        return "unknown", round(margin, 4)
    if noisy > clean:
        return "noisy", round(margin, 4)
    # clean side: slow vs fast by measured speech rate (final) or silence length (provisional)
    if speech_rate_wps is not None and math.isfinite(speech_rate_wps):
        slow_limit = float(cfg["classification"]["speech_rate_slow_wps"])
        if speech_rate_wps <= slow_limit:
            return "clean_slow", round(margin, 4)
        return "clean_fast", round(margin, 4)
    return "clean_slow", round(margin, 4)


def _r(v: Optional[float], nd: int = 2) -> Optional[float]:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), nd)
