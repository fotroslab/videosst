"""Pilot clip selection and candidate model comparison (section 6, T3).

- The pilot clip is selected deterministically from the scanned audio
  (max speech density in windows of pilot.duration_s, seeded tie-break),
  and the selection policy is recorded verbatim.
- Both candidates are decoded on the SAME clip; avg_logprob is recorded for
  each. This metric is NOT calibrated across different models/tokenizers;
  the decision is a documented heuristic and carries that warning in JSON.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .audio import AudioScan
from .backends import DecodeResult, get_backend
from .config import Config
from .vad import validate_profile_vad


@dataclass
class PilotClip:
    start_s: float
    end_s: float
    policy: str
    seed: Optional[int]
    speech_density: float

    def to_json(self) -> Dict[str, Any]:
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.end_s - self.start_s, 3),
            "policy": self.policy,
            "seed": self.seed,
            "speech_density": round(self.speech_density, 4),
        }


def select_pilot(scan: AudioScan, cfg: Config, duration_s: float) -> PilotClip:
    """Deterministic, auditable selection: dense-speech window, seeded jitter tie-break."""
    pcfg = cfg["pilot"]
    win_s = min(float(pcfg["duration_s"]), max(1.0, duration_s))
    frame_s = scan.frame_ms / 1000.0
    win_frames = max(1, int(round(win_s / frame_s)))
    flags = scan.speech_flags
    if flags.size < win_frames:
        flags = np.pad(flags, (0, win_frames - flags.size))
    # sliding-window speech density via cumulative sum
    cs = np.cumsum(np.concatenate([[0], flags.astype(np.int32)]))
    dens = (cs[win_frames:] - cs[:-win_frames]) / win_frames
    best = float(dens.max()) if dens.size else 0.0
    candidates = [i for i, d in enumerate(dens) if best - float(d) <= 0.02]
    if not candidates:
        candidates = [int(np.argmax(dens))] if dens.size else [0]
    seed = pcfg.get("seed")
    h = hashlib.sha256(f"{seed}:{duration_s:.2f}".encode()).digest()
    idx = candidates[int.from_bytes(h[:4], "big") % len(candidates)]
    start = idx * frame_s
    end = min(duration_s, start + win_s)
    return PilotClip(start_s=start, end_s=end, policy=str(pcfg.get("policy", "max_speech_density")),
                     seed=seed, speech_density=best)


@dataclass
class CandidateResult:
    alias: str
    name: str
    revision: str
    backend: str
    ok: bool
    avg_logprob: Optional[float]
    word_count: int
    text: str
    failure_reason: Optional[str] = None

    def to_json(self, redact_text: bool = True) -> Dict[str, Any]:
        return {
            "alias": self.alias,
            "name": self.name,
            "revision": self.revision,
            "backend": self.backend,
            "ok": self.ok,
            "avg_logprob": None if self.avg_logprob is None else round(self.avg_logprob, 4),
            "word_count": self.word_count,
            "failure_reason": self.failure_reason,
        }


@dataclass
class PilotDecision:
    clip: PilotClip
    candidates: List[CandidateResult]
    selected_alias: str
    selected_reason: str
    heuristic: bool
    fallback_used: bool
    warning: str = (
        "avg_logprob بین دو مدل با توکنایزر و آموزش متفاوت کالیبره نیست؛ این تصمیم heuristic است، "
        "نه ادعای دقت. تنها بنچمارک روی داده طلایی می‌تواند دقت را اثبات کند."
    )

    def used_model(self, cfg: Config) -> Dict[str, Any]:
        return cfg.model(self.selected_alias)

    def to_json(self) -> Dict[str, Any]:
        return {
            "clip": self.clip.to_json(),
            "candidates": [c.to_json() for c in self.candidates],
            "selected_id": cfg_name if (cfg_name := self._selected_name) else None,
            "selected_alias": self.selected_alias,
            "decision": self.selected_reason,
            "heuristic_confidence": self.heuristic,
            "metric_caveat": self.warning,
            "fallback_used": self.fallback_used,
        }

    @property
    def _selected_name(self) -> Optional[str]:
        for c in self.candidates:
            if c.alias == self.selected_alias:
                return c.name
        return None


def run_pilot(audio_path, cfg: Config, profile_name: str, clip: PilotClip,
              model_aliases: Optional[List[str]] = None,
              backend_provider=None) -> PilotDecision:
    aliases = model_aliases or ["persian_candidate", "safety_candidate"]
    profile = cfg.profile(profile_name)
    candidates: List[CandidateResult] = []
    for alias in aliases:
        model_cfg = dict(cfg.model(alias))
        model_cfg["_alias"] = alias
        try:
            backend = (backend_provider or get_backend)(cfg, model_cfg)
            vad_res = validate_profile_vad(profile_name, profile, str(model_cfg["backend"])).to_json()
            res: DecodeResult = backend.transcribe(
                audio_path, model_cfg=model_cfg, profile=profile, vad_resolved=vad_res,
                language=_pilot_language(cfg, res_language=None),
                start_s=clip.start_s, duration_s=max(0.1, clip.end_s - clip.start_s),
            )
            text = " ".join(s.text.strip() for s in res.segments).strip()
            words = sum(len(s.words) for s in res.segments)
            lps = [s.avg_logprob for s in res.segments if s.avg_logprob is not None]
            # duration-weighted mean logprob
            if lps and res.segments:
                weights = [max(1e-6, s.end - s.start) for s in res.segments if s.avg_logprob is not None]
                lp = float(np.average(lps, weights=weights))
            else:
                lp = None
            candidates.append(CandidateResult(
                alias=alias, name=model_cfg["name"], revision=str(model_cfg.get("revision") or ""),
                backend=str(model_cfg["backend"]), ok=bool(text), avg_logprob=lp,
                word_count=words, text=text,
                failure_reason=None if text else "خروجی خالی بود",
            ))
        except Exception as e:  # failure is recorded, never hidden
            candidates.append(CandidateResult(
                alias=alias, name=model_cfg["name"], revision=str(model_cfg.get("revision") or ""),
                backend=str(model_cfg["backend"]), ok=False, avg_logprob=None, word_count=0,
                text="", failure_reason=f"{type(e).__name__}: {e}",
            ))

    ok = [c for c in candidates if c.ok and c.avg_logprob is not None]
    persian_first = profile.get("model_preference") == "persian_first"
    margin = float(cfg["pilot"]["persian_margin"])
    selected = None
    reason = ""
    fallback = False
    if not ok:
        # nothing succeeded: select by profile preference anyway; transcribe will surface the error
        selected = "persian_candidate" if persian_first else "safety_candidate"
        reason = "هیچ مدلی در پایلوت موفق نشد؛ انتخاب بر پایه ترجیح پروفایل (خطا در مرحله رونویسی گزارش می‌شود)."
        fallback = True
    else:
        by_alias = {c.alias: c for c in ok}
        safety = by_alias.get("safety_candidate")
        persian = by_alias.get("persian_candidate")
        if persian_first:
            if persian and safety:
                if persian.avg_logprob >= safety.avg_logprob - margin:
                    selected = "persian_candidate"
                    reason = (f"مدل فارسی avg_logprob={persian.avg_logprob:.3f} در حاشیه مجاز "
                              f"({margin}) نسبت به large-v3 ({safety.avg_logprob:.3f}) است.")
                else:
                    selected = "safety_candidate"
                    reason = (f"مدل فارسی {persian.avg_logprob:.3f} خیلی پایین‌تر از large-v3 ({safety.avg_logprob:.3f}) "
                              f"با حاشیه {margin} بود؛ fallback شفاف به large-v3.")
                    fallback = True
            elif persian:
                selected, reason = "persian_candidate", "فقط مدل فارسی در پایلوت نتیجه داد."
            elif safety:
                selected, reason = "safety_candidate", "مدل فارسی در پایلوت شکست خورد؛ fallback به large-v3."
                fallback = True
        else:
            if safety:
                selected, reason = "safety_candidate", "ترجیح پروفایل large-v3 (پیش‌فرض محافظه‌کار)."
            else:
                selected, reason = "persian_candidate", "large-v3 شکست خورد؛ مدل فارسی به‌عنوان تنها گزینه موفق."
                fallback = True
    return PilotDecision(clip=clip, candidates=candidates, selected_alias=selected, selected_reason=reason,
                         heuristic=True, fallback_used=fallback)


RESPECT_OVERRIDE_KEY = "_respect_language_override"


def _pilot_language(cfg: Config, res_language: Optional[str]) -> Optional[str]:
    """Pilot decodes with the requested language only when the file language was
    locked (manual override / explicit config). In auto mode we let the decoder
    detect per sample and record the labels (policy: file-level lock later)."""
    if getattr(_pilot_language, "_requested", None) in ("fa", "en"):
        return str(getattr(_pilot_language, "_requested"))
    mode = cfg["language"]["mode"]
    return None if mode == "auto" else mode


def set_pilot_language(language: Optional[str]) -> None:
    _pilot_language._requested = language  # type: ignore[attr-defined]
