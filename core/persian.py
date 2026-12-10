"""Persian text normalization with time-safe raw/text mapping (section 13.7).

Every operation is:
- always applied only when the locked language is 'fa' (caller's job),
- auditable: the list of applied operations is recorded,
- reversible per word: words[].raw is kept untouched, words[].text is normalized,
- never converts colloquial to formal, never touches URLs, latin terms, digits
  unless the digit rule is explicitly enabled (it only maps to Persian glyphs).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

ARABIC_TO_PERSIAN = {
    "\u064a": "\u06cc",  # ي -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u06c0": "\u0647\u0654",  # ۀ -> هٔ
    "\u0640": "",  # tatweel removed
}

ARABIC_INDIC_DIGITS = {ord(c): ord(p) for c, p in zip("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")}
EXTENDED_ARABIC_INDIC_DIGITS = {ord(c): ord(p) for c, p in zip("۰۱۲۳۴۵۶۷۸۹", "۰۱۲۳۴۵۶۷۸۹")}
ENGLISH_DIGITS = {ord(c): ord(p) for c, p in zip("0123456789", "۰۱۲۳۴۵۶۷۸۹")}

ZWNJ = "\u200c"

# Prefixes that take a ZWNJ when attached to a following verb/word.
_ZWNJ_PREFIXES = ("می", "نمی")
_VERB_STARTERS = set("آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی")
# Common plural/possessive suffixes that attach with ZWNJ when preceded by a
# letter and followed by nothing else in the token.
_SUFFIXES = ("ها", "های", "هایی", "تر", "ترین")
_URL_RE = re.compile(r"^(https?://\S+|www\.\S+|\S+@\S+\.\S+)$", re.IGNORECASE)
_ZWNJ_SENTENCE_RE = re.compile(r"(?<![\u0600-\u06FF])(می|نمی) ([\u0600-\u06FF]{2,})")
_LATIN_RE = re.compile(r"^[A-Za-z0-9\-\_\.\+#@/]+$")
_PUNCT_SPACE_RE = re.compile(r"\s+([،؛:!؟\.\)\]\}»])")
_SPACE_PUNCT_RE = re.compile(r"([\(\[\{«])\s+")


def _is_persian_letter(ch: str) -> bool:
    return "\u0621" <= ch <= "\u064a" or "\u067e" <= ch <= "\u06cc" or ch in "\u0698\u06af"


def _looks_latin(token: str) -> bool:
    return bool(_LATIN_RE.match(token)) and bool(re.search(r"[A-Za-z]", token))


@dataclass
class NormalizeResult:
    text: str
    raw: str
    ops: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {"text": self.text, "raw": self.raw, "ops": self.ops}


class PersianNormalizer:
    def __init__(self, cfg_persian: Dict[str, Any]) -> None:
        self.cfg = cfg_persian
        self.enabled = bool(cfg_persian.get("normalization", True))

    # ------------------------------------------------------------------ public
    def normalize_token(self, token: str) -> Tuple[str, List[str]]:
        """Normalize a single token. URLs and latin tokens are preserved verbatim."""
        ops: List[str] = []
        if not self.enabled or not token:
            return token, ops
        if _URL_RE.match(token) or _looks_latin(token):
            return token, ["preserved:url_or_latin"]
        t = token
        if self.cfg.get("fix_arabic_chars", True):
            for a, p in ARABIC_TO_PERSIAN.items():
                if a in t:
                    t = t.replace(a, p)
                    ops.append("arabic_chars")
        if self.cfg.get("digits_to_persian", True):
            new = t.translate(ARABIC_INDIC_DIGITS).translate(ENGLISH_DIGITS)
            if new != t:
                t = new
                ops.append("digits_to_persian")
        if self.cfg.get("zwnj_rules", True):
            t2 = self._apply_zwnj(t)
            if t2 != t:
                t = t2
                ops.append("zwnj")
        if self.cfg.get("collapse_stutter", True):
            t2 = self._collapse_stutter(t)
            if t2 != t:
                t = t2
                ops.append("collapse_stutter")
        return t, ops

    def normalize_text(self, text: str) -> NormalizeResult:
        """Token-level normalization; whitespace/punctuation spacing at string level."""
        ops: List[str] = []
        pieces = text.split(" ")
        out: List[str] = []
        for p in pieces:
            if not p:
                out.append(p)
                continue
            # keep attached punctuation out of token rules
            m = re.match(r"^([\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFCA-Za-z0-9\-\_\.\+\#@/]+)([،؛:!؟\.\,\(\)\[\]«»\"]*)$", p)
            if m and m.group(2):
                core, tail = m.group(1), m.group(2)
                nt, o = self.normalize_token(core)
                out.append(nt + tail)
                ops.extend(o)
            else:
                nt, o = self.normalize_token(p)
                out.append(nt)
                ops.extend(o)
        res = " ".join(out)
        if self.enabled and self.cfg.get("punctuation_spacing", True):
            before = res
            res = _PUNCT_SPACE_RE.sub(r"\1", res)
            res = _SPACE_PUNCT_RE.sub(r"\1", res)
            if res != before:
                ops.append("punct_spacing")
        # dedupe ops but keep order
        seen = set()
        uniq_ops = [o for o in ops if not (o in seen or seen.add(o))]
        return NormalizeResult(text=res, raw=text, ops=uniq_ops)

    def normalize_words(self, words: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
        """words: [{text, start, end, ...}] -> copy with .raw kept and .text normalized."""
        out: List[Dict[str, Any]] = []
        all_ops: List[str] = []
        for w in words:
            raw = str(w.get("text", ""))
            nt, ops = self.normalize_token(raw)
            nw = dict(w)
            nw["raw"] = raw
            nw["text"] = nt
            out.append(nw)
            all_ops.extend(ops)
        seen = set()
        return out, [o for o in all_ops if not (o in seen or seen.add(o))]

    # ------------------------------------------------------------------ rules
    def _apply_zwnj(self, t: str) -> str:
        # "می روم" / "می روم" already separated: handled at string level by the caller;
        # here we handle attached forms like "میروم" -> "می‌روم" only when the
        # remainder is a plausible verb (starts with a Persian letter and length>2).
        for prefix in _ZWNJ_PREFIXES:
            if t.startswith(prefix) and len(t) > len(prefix) + 2:
                rest = t[len(prefix):]
                if rest[0] in _VERB_STARTERS and not rest.startswith(ZWNJ):
                    # avoid breaking words that merely begin with these letters
                    # e.g. "میلاد" -> must NOT become "می‌لاد".
                    if t in _KNOWN_FALSE_POSITIVES:
                        continue
                    return prefix + ZWNJ + rest
        for suf in _SUFFIXES:
            if t.endswith(suf) and len(t) > len(suf) + 2 and ZWNJ not in t:
                stem = t[: -len(suf)]
                if stem[-1] in _VERB_STARTERS and t not in _KNOWN_FALSE_POSITIVES:
                    return stem + ZWNJ + suf
        return t

    def _collapse_stutter(self, t: str) -> str:
        # conservative: only exact immediate repeats of short tokens separated
        # by hyphen/space are handled at string level; single-token repeats like
        # "من من" are NOT collapsed automatically (could be meaningful).
        max_len = int(self.cfg.get("stutter_max_token_len", 4))
        m = re.match(r"^(.{1,%d})-\1$" % max_len, t)
        if m:
            return m.group(1)
        return t

    def normalize_sentence_zwnj(self, text: str) -> str:
        """Space-separated prefix case: "می روم" -> "می‌روم" (conservative)."""
        if not (self.enabled and self.cfg.get("zwnj_rules", True)):
            return text

        def _join(m: "re.Match[str]") -> str:
            rest = m.group(2)
            if rest in _KNOWN_FALSE_POSITIVES:
                return m.group(0)
            return m.group(1) + ZWNJ + rest

        return _ZWNJ_SENTENCE_RE.sub(_join, text)


# Words that start with mi-/nemi- but must not take a ZWNJ (proper nouns etc.)
_KNOWN_FALSE_POSITIVES = {
    "میلاد", "مینا", "مهدی", "میز", "میزان", "میدان", "میکا", "میگو", "میوه",
    "میهن", "نمین", "نمیوه",
}


def normalize_full(text: str, cfg_persian: Dict[str, Any]) -> NormalizeResult:
    n = PersianNormalizer(cfg_persian)
    res = n.normalize_text(text)
    res.text = n.normalize_sentence_zwnj(res.text)
    if res.text != res.raw and "zwnj_sentence" not in res.ops:
        res.ops.append("zwnj_sentence")
    # NFKC only for safety on Persian presentation forms
    before = res.text
    res.text = unicodedata.normalize("NFKC", res.text)
    if res.text != before:
        res.ops.append("nfkc")
    return res
