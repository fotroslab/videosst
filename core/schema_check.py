"""Lightweight schema validation for output JSON documents (schema_version 1.0).

Used by tests and the UI to warn when an output drifts from docs/schema.md.
Not a full JSON-Schema engine: checks presence, types and enum values of the
documented fields.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "1.0"

TOP_REQUIRED = ("schema_version", "source", "config", "condition", "model", "language",
                "segments", "quality", "runtime")
SEGMENT_REQUIRED = ("start", "end", "text", "avg_logprob", "no_speech_prob", "review", "words",
                    "speaker", "alignment")
LANGUAGE_ENUMS = {
    "segmentation_mode": {"auto", "silence", "timestamp"},
}


def check_document(doc: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    if not isinstance(doc, dict):
        return ["سند JSON باید نگاشت باشد."]
    if doc.get("schema_version") != SCHEMA_VERSION:
        issues.append(f"schema_version باید «{SCHEMA_VERSION}» باشد، دریافت: {doc.get('schema_version')!r}")
    for k in TOP_REQUIRED:
        if k not in doc:
            issues.append(f"کلید الزامی «{k}» موجود نیست.")
    src = doc.get("source") or {}
    for k in ("path_name", "sha256", "size_bytes", "duration_s"):
        if k not in src:
            issues.append(f"source.{k} موجود نیست.")
    lang = doc.get("language") or {}
    if lang.get("segmentation_mode") not in LANGUAGE_ENUMS["segmentation_mode"]:
        issues.append(f"language.segmentation_mode نامعتبر: {lang.get('segmentation_mode')!r}")
    segs = doc.get("segments")
    if not isinstance(segs, list):
        issues.append("segments باید فهرست باشد.")
        return issues
    prev_end = -1.0
    for i, s in enumerate(segs):
        if not isinstance(s, dict):
            issues.append(f"segments[{i}] نگاشت نیست.")
            continue
        for k in SEGMENT_REQUIRED:
            if k not in s:
                issues.append(f"segments[{i}].{k} موجود نیست.")
        try:
            st_, en_ = float(s["start"]), float(s["end"])
            if en_ < st_:
                issues.append(f"segments[{i}] پایان قبل از شروع است.")
            if st_ < prev_end - 0.05:
                issues.append(f"segments[{i}] ترتیب زمانی صعودی نیست.")
            prev_end = max(prev_end, en_)
        except (KeyError, TypeError, ValueError):
            issues.append(f"segments[{i}] زمان نامعتبر.")
        for w in s.get("words") or []:
            if "text" not in w or "start" not in w or "end" not in w:
                issues.append(f"segments[{i}] کلمه بدون text/start/end.")
                break
    return issues
