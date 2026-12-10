"""Output writers: TXT (paragraphs), SRT (standard, ascending) and versioned JSON.

Schema contract: docs/schema.md, schema_version "1.0". Missing/unavailable fields
are null - never invented values.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .postprocess import Segment, build_paragraphs, paragraphs_text, Word

SCHEMA_VERSION = "1.0"


def _atomic_write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def _srt_time(t: float) -> str:
    if t < 0:
        t = 0.0
    ms = int(round(t * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_txt(segments: Sequence[Segment], cfg, path: Path) -> Path:
    paras = build_paragraphs(segments, cfg)
    return _atomic_write(path, paragraphs_text(paras))


def write_srt(segments: Sequence[Segment], path: Path, *, speaker_prefix: bool = False) -> Path:
    lines: List[str] = []
    last_end = 0.0
    for i, seg in enumerate(segments, start=1):
        start = max(0.0, seg.start)
        end = max(start + 0.001, seg.end)
        if start < last_end:
            start = last_end  # keep SRT strictly ascending
            end = max(start + 0.001, seg.end)
        last_end = end
        text = seg.text.strip()
        if speaker_prefix and seg.speaker:
            text = f"[{seg.speaker}] {text}"
        lines.append(str(i))
        lines.append(f"{_srt_time(start)} --> {_srt_time(end)}")
        lines.append(text)
        lines.append("")
    return _atomic_write(path, "\n".join(lines) + ("\n" if lines else ""))


def build_json(
    *,
    source: Dict[str, Any],
    config_snapshot: Dict[str, Any],
    versions: Dict[str, Any],
    condition: Dict[str, Any],
    model: Dict[str, Any],
    language: Dict[str, Any],
    segments: Sequence[Segment],
    quality: Dict[str, Any],
    runtime: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "config": {"resolved_snapshot": config_snapshot, "versions": versions},
        "condition": condition,
        "model": model,
        "language": language,
        "segments": [s.to_json() for s in segments],
        "quality": quality,
        "runtime": runtime,
    }
    if extra:
        doc.update(extra)
    return doc


def write_json(doc: Dict[str, Any], path: Path) -> Path:
    return _atomic_write(path, json.dumps(doc, ensure_ascii=False, indent=2))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def library_versions() -> Dict[str, Any]:
    import platform
    import sys

    out: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        from importlib.metadata import version as _ver

        out["streamlit"] = _ver("streamlit")
    except Exception:
        out["streamlit"] = None
    try:
        import ctranslate2

        out["ctranslate2"] = ctranslate2.__version__
    except Exception:
        out["ctranslate2"] = None
    try:
        import faster_whisper  # noqa: F401

        from importlib.metadata import version

        out["faster_whisper"] = version("faster-whisper")
    except Exception:
        out["faster_whisper"] = None
    try:
        from importlib.metadata import version as _v

        out["transformers"] = _v("transformers")
    except Exception:
        out["transformers"] = None
    try:
        from importlib.metadata import version as _v

        out["numpy"] = _v("numpy")
    except Exception:
        out["numpy"] = None
    return out


def hardware_info() -> Dict[str, Any]:
    import shutil

    info: Dict[str, Any] = {"cpu_count": os.cpu_count()}
    try:
        import psutil

        vm = psutil.virtual_memory()
        info.update({"ram_total_gb": round(vm.total / 1024 ** 3, 2), "ram_available_gb": round(vm.available / 1024 ** 3, 2)})
    except Exception:
        info.update({"ram_total_gb": None, "ram_available_gb": None})
    info["gpu"] = "unavailable"
    try:
        import subprocess

        p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
        if p.returncode == 0 and p.stdout.strip():
            info["gpu"] = p.stdout.strip().splitlines()[0]
    except Exception:
        pass
    info["disk_free_gb"] = round(shutil.disk_usage(Path.cwd()).free / 1024 ** 3, 2)
    return info
