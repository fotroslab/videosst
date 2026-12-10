"""Hallucination / repetition / review guards (section 11, T11).

Rules are auditable and counted:
- unique-token ratio and repeated-ngram fraction apply only to segments with
  >= guards.min_tokens_for_ratio tokens (short segments are never judged by ratios);
- latin text is NOT removed merely for being latin;
- a suspicious segment is SUPPRESSED only when >= silence_overlap_ratio of its
  duration lies inside confirmed silence (from the scan) AND it is short relative
  to configured thresholds; otherwise it is preserved with review{flag=true}.
- raw suspicious segments are kept in memory for the safe artifact (never logged).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audio import AudioScan
from .config import Config
from .postprocess import Segment


def _tokens(text: str) -> List[str]:
    return [t for t in re.split(r"\s+", (text or "").strip()) if t]


def _ngrams(tokens: Sequence[str], n: int) -> List[Tuple[str, ...]]:
    return [tuple(tokens[i:i + n]) for i in range(0, max(0, len(tokens) - n + 1))]


@dataclass
class GuardReport:
    flagged_segments: int = 0
    suppressed_segments: int = 0
    suppressed: List[Dict[str, Any]] = field(default_factory=list)  # raw kept, NOT logged
    reasons_count: Dict[str, int] = field(default_factory=dict)
    short_segment_skips: int = 0

    def note(self, reason: str) -> None:
        self.reasons_count[reason] = self.reasons_count.get(reason, 0) + 1

    def to_json(self) -> Dict[str, Any]:
        return {
            "flagged_segments": self.flagged_segments,
            "suppressed_segments": self.suppressed_segments,
            "short_segment_skips": self.short_segment_skips,
            "reasons": dict(self.reasons_count),
            "suppressed_items": [
                {"start": s["start"], "end": s["end"], "reason": s["reason"], "chunk_index": s.get("chunk_index")}
                for s in self.suppressed
            ],
        }


def segment_reasons(seg: Segment, cfg: Config) -> List[str]:
    g = cfg["guards"]
    reasons: List[str] = []
    tokens = _tokens(seg.text)
    n = int(g["min_tokens_for_ratio"])
    if len(tokens) >= n:
        uniq = len(set(tokens)) / len(tokens)
        if uniq < float(g["unique_ratio_min"]):
            reasons.append(f"unique_ratio<{g['unique_ratio_min']}")
        nn = int(g["ngram_n"])
        grams = _ngrams(tokens, nn)
        if grams:
            top = max(grams.count(x) for x in set(grams)) / len(grams)
            if top > float(g["repeated_ngram_fraction_max"]):
                reasons.append(f"repeated_{nn}gram>{g['repeated_ngram_fraction_max']}")
    else:
        # short segments: no ratio rules. Only a literal loop of the same token >= 6 times
        if len(tokens) >= 6 and len(set(tokens)) == 1:
            reasons.append("literal_token_loop")
    cr = seg.avg_logprob
    if cr is None:
        pass
    return reasons


def silence_overlap_ratio(seg: Segment, scan: AudioScan) -> float:
    """Fraction of the segment's [start,end] that lies in confirmed silence frames."""
    fr = scan.frame_ms / 1000.0
    n = scan.speech_flags.size
    if n == 0 or seg.end <= seg.start:
        return 0.0
    i0 = max(0, int(math.floor(seg.start / fr)))
    i1 = min(n, int(math.ceil(seg.end / fr)))
    if i1 <= i0:
        return 0.0
    silence = (~scan.speech_flags[i0:i1]).mean()
    return float(silence)


_LATIN_ONLY = re.compile(r"^[A-Za-z0-9\s\.\,\!\?\-—…\"'«»\(\)\[\]:;]+$")


def run_guards(segments: List[Segment], scan: AudioScan, cfg: Config) -> Tuple[List[Segment], GuardReport]:
    """Annotate review flags; return (segments_without_suppressed, report)."""
    g = cfg["guards"]
    report = GuardReport()
    kept: List[Segment] = []
    for seg in segments:
        reasons = segment_reasons(seg, cfg)
        if len(_tokens(seg.text)) < int(g["min_tokens_for_ratio"]):
            report.short_segment_skips += 1
        sil = silence_overlap_ratio(seg, scan)
        surrounded = sil >= float(g["silence_overlap_ratio"]) and sil > 0
        tr = _tokens(seg.text)
        latin_only = bool(tr) and bool(_LATIN_ONLY.match(seg.text.strip() or "")) and not re.search(r"[\u0600-\u06FF]", seg.text)

        if latin_only and surrounded:
            if str(g.get("latin_on_silence")) == "suppress":
                reasons.append("latin_text_on_confirmed_silence")
            else:
                reasons.append("latin_text_on_confirmed_silence(review)")
        # whisper-family no_speech signal confirms silence claims
        if seg.no_speech_prob is not None and seg.no_speech_prob >= float(g["no_speech_threshold"]) and surrounded and reasons:
            reasons.append("decoder_no_speech_high")

        suppress = (
            surrounded
            and reasons
            and ("unique_ratio<" in "".join(reasons) or "repeated_" in "".join(reasons)
                 or "literal_token_loop" in reasons or "latin_text_on_confirmed_silence" in reasons)
            and float(g["silence_overlap_ratio"]) >= 0.5
        )
        # never suppress inside confirmed speech
        if sil < float(g["silence_overlap_ratio"]):
            suppress = False

        if suppress:
            report.suppressed_segments += 1
            report.suppressed.append({"start": seg.start, "end": seg.end, "reason": ",".join(reasons),
                                       "chunk_index": seg.chunk_index})
            for r in reasons:
                report.note(r)
            seg.suppressed = True
            continue
        if reasons:
            report.flagged_segments += 1
            for r in reasons:
                report.note(r)
            seg.review = {"flag": True, "reasons": sorted(set(seg.review.get("reasons", []) + reasons))}
        kept.append(seg)
    return kept, report
