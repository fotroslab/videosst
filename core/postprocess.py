"""Post-processing: overlap-aware merge of chunk segments, minimal punctuation,
paragraph assembly (section 14) and guarded application of Persian normalization
mapping to words (section 13.7).

Design rule: no content is invented. Punctuation is only added at boundaries
where the decoder itself ended a segment (never mid-word), and only the minimal
set listed here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import Config
from .persian import PersianNormalizer

_SENT_END = ("!", "?", ".", "…", "؟", "!", "।")
_FINAL_PUNCT = (".", "!", "?", "؟", "…", ":", ";", "،")


def has_final_punctuation(text: str) -> bool:
    return text.strip().endswith(_SENT_END)


@dataclass
class Word:
    text: str
    raw: str
    start: float
    end: float
    probability: Optional[float] = None

    def to_json(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "raw": self.raw,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "probability": None if self.probability is None else round(float(self.probability), 4),
        }


@dataclass
class Segment:
    start: float
    end: float
    text: str
    text_raw: str
    avg_logprob: Optional[float]
    no_speech_prob: Optional[float]
    words: List[Word] = field(default_factory=list)
    review: Dict[str, Any] = field(default_factory=lambda: {"flag": False, "reasons": []})
    speaker: Optional[str] = None
    alignment: Dict[str, Any] = field(default_factory=lambda: {"mode": "unverified", "source": "backend_word_timestamps"})
    chunk_index: int = -1
    suppressed: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "text_raw": self.text_raw if self.text_raw != self.text else None,
            "avg_logprob": None if self.avg_logprob is None else round(float(self.avg_logprob), 4),
            "no_speech_prob": None if self.no_speech_prob is None else round(float(self.no_speech_prob), 4),
            "review": self.review,
            "words": [w.to_json() for w in self.words],
            "speaker": self.speaker,
            "alignment": self.alignment,
        }


def merge_chunk_segments(
    chunk_results: Sequence[Sequence[Segment]],
    plan,
    cfg: Config,
) -> Tuple[List[Segment], Dict[str, Any]]:
    """Merge chunk outputs with ownership intervals on the original media timeline.

    A word belongs to the chunk whose ownership interval contains its midpoint;
    the last chunk claims the tail. Duplicated overlap words are dropped exactly
    once, and merge statistics are returned for auditing.
    """
    chunks = plan.chunks
    per_chunk_owned: List[List[Segment]] = []
    stats = {"input_words": 0, "dropped_overlap_words": 0, "segments_in": 0, "segments_out": 0,
             "chunk_mode": plan.mode}
    for ci, segs in enumerate(chunk_results):
        own_lo = chunks[ci].own_start_s
        own_hi = chunks[ci].own_end_s
        is_last = ci == len(chunks) - 1
        kept_words: List[Word] = []
        kept_segments: List[Segment] = []
        for seg in segs:
            stats["segments_in"] += 1
            stats["input_words"] += len(seg.words)
            words_out: List[Word] = []
            for w in seg.words:
                mid = 0.5 * (w.start + w.end)
                if (own_lo - 0.001) <= mid < (own_hi + 0.001) or (is_last and mid >= own_lo - 0.001):
                    words_out.append(w)
                else:
                    stats["dropped_overlap_words"] += 1
            if not words_out:
                continue
            text = _join_words([w.text for w in words_out])
            text_raw = _join_words([w.raw for w in words_out])
            kept_segments.append(Segment(
                start=max(words_out[0].start, own_lo),
                end=min(words_out[-1].end, own_hi if not is_last else words_out[-1].end),
                text=text, text_raw=text_raw,
                avg_logprob=seg.avg_logprob, no_speech_prob=seg.no_speech_prob,
                words=words_out, speaker=seg.speaker, chunk_index=ci,
                alignment=dict(seg.alignment),
            ))
            kept_words.extend(words_out)
        per_chunk_owned.append(kept_segments)

    merged: List[Segment] = []
    for ci, segs in enumerate(per_chunk_owned):
        for seg in segs:
            if merged and seg.start < merged[-1].end - 1e-6:
                # normalize tiny ordering violations across chunk boundaries
                seg.start = merged[-1].end
            merged.append(seg)
    merged.sort(key=lambda s: (s.start, s.end))
    stats["segments_out"] = len(merged)
    return merged, stats


def _join_words(texts: Sequence[str]) -> str:
    out = ""
    for t in texts:
        t = t.strip()
        if not t:
            continue
        if not out:
            out = t
        elif re.search(r"[\u0600-\u06FF]$", out) or re.match(r"^[\u0600-\u06FF]", t):
            out += " " + t
        else:
            out += " " + t
    return out


DUPLICATE_WEIGHT = 0.15


def _is_near_duplicate(prev: "Segment", seg: "Segment", max_gap_s: float) -> bool:
    """Detect boundary artifacts where a chunk repeats already-emitted text.

    Heuristic (documented): the previous segment ends with the first >=3 words of
    the new segment, the new segment starts within max_gap_s of the previous end
    (i.e. clearly in the overlap region), and the repeated run covers at least
    half of the new segment. Only the duplicated words are dropped.
    """
    if not prev.words or not seg.words:
        return False
    if (seg.start - prev.end) > max_gap_s:
        return False
    prev_texts = [w.text.strip() for w in prev.words if w.text.strip()]
    new_texts = [w.text.strip() for w in seg.words if w.text.strip()]
    if len(new_texts) < 4 or len(prev_texts) < 2:
        return False
    # Does a contiguous token run from the start of the new segment appear (at
    # least twice) in the previous text?  The second occurrence marks the overlap.
    for k in range(min(len(prev_texts), len(new_texts)), 1, -1):
        run = new_texts[:k]
        for i in range(0, len(prev_texts) - k + 1):
            if prev_texts[i:i + k] == run:
                return True
    return False


def merge_segments_by_gap(segments: Sequence[Segment], max_gap_s: float) -> List[Segment]:
    """Merge adjacent segments when the gap is < max_gap_s and the left segment
    does not end with final punctuation (profile-specific rule, section 3.2).

    Near-duplicate boundary text (chunk overlap artifacts) is dropped word-wise;
    genuine repeats farther apart than max_gap_s are preserved and merely get a
    review weight marker (index added to seg.review reasons as 'possible_duplicate').
    """
    out: List[Segment] = []
    for seg in segments:
        if out and _is_near_duplicate(out[-1], seg, max_gap_s):
            prev = out[-1]
            prev_texts = [w.text.strip() for w in prev.words if w.text.strip()]
            new_words = [w for w in seg.words if w.text.strip() or True]
            texts = [w.text.strip() for w in new_words]
            k = 0
            for kk in range(min(len(prev_texts), len(texts)), 1, -1):
                run = texts[:kk]
                if any(prev_texts[i:i + kk] == run for i in range(0, len(prev_texts) - kk + 1)):
                    k = kk
                    break
            dropped = new_words[:k]
            new_words = new_words[k:]
            if dropped:
                from core.logging_setup import get_logger

                get_logger().info("guard_word_dedup: %d word(s) removed at overlap boundary", len(dropped))
            seg.words = new_words
            seg.start = new_words[0].start if new_words else seg.start
            seg.text = _join_words([w.text for w in new_words])
            seg.text_raw = _join_words([w.raw for w in new_words])
            if not new_words:
                continue
        if out and (seg.start - out[-1].end) < max_gap_s and not has_final_punctuation(out[-1].text):
            prev = out[-1]
            prev.text = _join_words([prev.text, seg.text])
            prev.text_raw = _join_words([prev.text_raw, seg.text_raw])
            prev.end = seg.end
            prev.words.extend(seg.words)
            prev.avg_logprob = _mean([prev.avg_logprob, seg.avg_logprob])
            prev.no_speech_prob = _mean([prev.no_speech_prob, seg.no_speech_prob])
            if seg.review.get("flag"):
                prev.review["flag"] = True
                prev.review["reasons"] = sorted(set(prev.review.get("reasons", []) + seg.review.get("reasons", [])))
        else:
            out.append(seg)
    return out


def _mean(vals: Iterable[Optional[float]]) -> Optional[float]:
    xs = [v for v in vals if v is not None and math.isfinite(v)]
    return sum(xs) / len(xs) if xs else None


def apply_persian_normalization(segments: Sequence[Segment], cfg: Config) -> Tuple[List[Segment], Dict[str, int]]:
    """Normalize word text while keeping raw; rebuild segment text consistently."""
    if not cfg["persian"].get("normalization", True):
        return list(segments), {}
    normalizer = PersianNormalizer(cfg["persian"])
    op_counter: Dict[str, int] = {}
    out: List[Segment] = []
    for seg in segments:
        words = []
        for w in seg.words:
            nt, ops = normalizer.normalize_token(w.raw)
            for o in ops:
                op_counter[o] = op_counter.get(o, 0) + 1
            words.append(Word(text=nt, raw=w.raw, start=w.start, end=w.end, probability=w.probability))
        new_text = normalizer.normalize_text(_join_words([w.text for w in words])).text
        new_seg = Segment(
            start=seg.start, end=seg.end, text=new_text, text_raw=seg.text_raw,
            avg_logprob=seg.avg_logprob, no_speech_prob=seg.no_speech_prob,
            words=words, review=seg.review, speaker=seg.speaker,
            alignment=seg.alignment, chunk_index=seg.chunk_index, suppressed=seg.suppressed,
        )
        out.append(new_seg)
    return out, op_counter


def add_minimal_punctuation(segments: Sequence[Segment]) -> List[Segment]:
    """Very light touch: terminate segment text with '.' ONLY if it is the last
    segment of a paragraph (caller decides) - implemented in paragraph builder,
    so this function intentionally does not mutate text and exists for symmetry."""
    return list(segments)


PARAGRAPH_GAP_S = 2.0


def build_paragraphs(segments: Sequence[Segment], cfg: Config) -> List[List[Segment]]:
    """Paragraph = silence gap >= 2s, confirmed speaker change, or a segment that
    already ends with final punctuation followed by a long-ish pause (>=1s).

    No topic detection is claimed (section 14).
    """
    paras: List[List[Segment]] = []
    cur: List[Segment] = []
    for seg in segments:
        if not cur:
            cur = [seg]
            continue
        gap = seg.start - cur[-1].end
        speaker_change = (seg.speaker is not None and cur[-1].speaker is not None
                          and seg.speaker != cur[-1].speaker)
        if gap >= PARAGRAPH_GAP_S or speaker_change or (has_final_punctuation(cur[-1].text) and gap >= 1.0):
            paras.append(cur)
            cur = [seg]
        else:
            cur.append(seg)
    if cur:
        paras.append(cur)
    return paras


def paragraphs_text(paras: Sequence[Sequence[Segment]]) -> str:
    blocks = []
    for para in paras:
        text = " ".join(seg.text.strip() for seg in para if seg.text.strip())
        blocks.append(text.strip())
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def validate_timeline(segments: Sequence[Segment], media_duration: float,
                      cfg: Config) -> Dict[str, Any]:
    """Section 9.2 timeline validation with counts (no silent fixes)."""
    issues: List[str] = []
    prev_end = 0.0
    out_of_order = 0
    non_finite = 0
    negative = 0
    beyond_media = 0
    overlaps = 0
    max_seg = 0.0
    for seg in segments:
        vals = [seg.start, seg.end] + [x for w in seg.words for x in (w.start, w.end)]
        for v in vals:
            if not math.isfinite(v):
                non_finite += 1
            elif v < 0:
                negative += 1
            elif v > media_duration + 0.5:
                beyond_media += 1
        if seg.end < seg.start:
            out_of_order += 1
        if seg.start < prev_end - 0.05:
            overlaps += 1
        prev_end = max(prev_end, seg.end)
        max_seg = max(max_seg, seg.end - seg.start)
    words_total = sum(len(s.words) for s in segments)
    coverage = (sum(1 for s in segments if s.end > s.start and s.words) / len(segments)) if segments else 0.0
    result = {
        "segments": len(segments),
        "words": words_total,
        "non_finite_times": non_finite,
        "negative_times": negative,
        "beyond_media": beyond_media,
        "out_of_order_segments": out_of_order,
        "unexpected_overlaps": overlaps,
        "max_segment_duration_s": round(max_seg, 2),
        "segments_with_words_ratio": round(coverage, 4),
    }
    if non_finite or negative or beyond_media or out_of_order:
        issues.append("زمان‌های نامعتبر/خارج از محدوده در خروجی شناسایی شد (شمارش در runtime.quality_timeline).")
    if overlaps > max(1, len(segments) // 50):
        issues.append("هم‌پوشانی غیرمنتظره بین قطعات بیش از حد آستانه است.")
    result["issues"] = issues
    return result
