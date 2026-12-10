"""Checkpointing: atomic writes, corruption recovery, invalidation, locking.

File: <checkpoints_dir>/<input_hash>.checkpoint.json (+ .lock beside it).
Privacy: a checkpoint may contain private transcript text -> documented in README
(location, permissions 0600, retention policy from storage.checkpoint_retention).

Compatibility: a checkpoint is used for resume only when ALL of these match:
  schema version, source sha256, resolved-config hash, algorithm version,
  selected model name + revision, backend, profile, preprocessing flag,
  language lock policy. Any difference -> parts are NOT reused; a distinct
  checkpoint file (with a suffix trace) is created instead.
"""

from __future__ import annotations

import errno
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .errors import MESSAGES_FA, CoreError

# قفل فایل: fcntl روی لینوکس/مک، msvcrt روی ویندوز.
# این ماژول هرگز در زمان import خطا نمی‌دهد؛ فقط روی سکوی پشتیبانی‌نشده
# قفل را نادیده می‌گیرد (با هشدار در داده‌ی چک‌پوینت ثبت می‌شود).
try:  # POSIX
    import fcntl as _fcntl
    _LOCK_BACKEND = "fcntl"
except ImportError:  # Windows / other
    _fcntl = None
    try:
        import msvcrt as _msvcrt
        _LOCK_BACKEND = "msvcrt"
    except ImportError:
        _msvcrt = None
        _LOCK_BACKEND = "none"

CHECKPOINT_VERSION = "1.0"
ALGORITHM_VERSION = "2026.12.1"


@dataclass
class CheckpointKey:
    input_sha256: str
    config_hash: str
    model_name: str
    model_revision: str
    backend: str
    profile: str
    preprocessing: str
    language_policy: str

    def fingerprint(self) -> Dict[str, Any]:
        return {
            "version": CHECKPOINT_VERSION,
            "algorithm_version": ALGORITHM_VERSION,
            "input_sha256": self.input_sha256,
            "config_hash": self.config_hash,
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "backend": self.backend,
            "profile": self.profile,
            "preprocessing": self.preprocessing,
            "language_policy": self.language_policy,
        }

    def short_tag(self) -> str:
        import hashlib

        blob = json.dumps(self.fingerprint(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:8]


class CheckpointLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = None

    def __enter__(self) -> "CheckpointLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w")
        try:
            self._acquire()
        except OSError as e:
            if e.errno in (errno.EACCES, errno.EAGAIN, getattr(errno, "EDEADLK", 35), 13, 36):
                self._fh.close()
                raise CoreError("checkpoint_locked", MESSAGES_FA["checkpoint_locked"].format(path=str(self.path)))
            self._fh.close()
            raise
        self._fh.write(f"pid={os.getpid()} time={time.time()}\n")
        self._fh.flush()
        return self

    def _acquire(self) -> None:
        """قفل انحصاری غیرمسدودکننده، متناسب با سکو."""
        if _LOCK_BACKEND == "fcntl":
            _fcntl.flock(self._fh.fileno(), _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        elif _LOCK_BACKEND == "msvcrt":
            try:
                _msvcrt.locking(self._fh.fileno(), _msvcrt.LK_NBLCK, 1)
            except OSError:
                self._fh.seek(0, 2)
                self._fh.write(" ")
                self._fh.flush()
                _msvcrt.locking(self._fh.fileno(), _msvcrt.LK_NBLCK, 1)

    def __exit__(self, *exc) -> None:
        if self._fh:
            try:
                if _LOCK_BACKEND == "fcntl":
                    _fcntl.flock(self._fh.fileno(), _fcntl.LOCK_UN)
                elif _LOCK_BACKEND == "msvcrt":
                    try:
                        self._fh.seek(0, 2)
                        _msvcrt.locking(self._fh.fileno(), _msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
            finally:
                self._fh.close()


@dataclass
class Checkpoint:
    path: Path
    data: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)

    @property
    def completed(self) -> List[int]:
        return list(self.data.get("completed_chunks", []))

    @property
    def chunk_results(self) -> Dict[str, Any]:
        return self.data.get("chunk_results", {})

    def is_valid_for(self, key: CheckpointKey) -> (bool, str):
        want = key.fingerprint()
        have = self.data.get("fingerprint", {})
        diffs = [k for k in want if have.get(k) != want[k]]
        return (not diffs, ", ".join(diffs))


def checkpoint_paths(cfg, key: CheckpointKey) -> Path:
    d = cfg.checkpoints_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key.input_sha256[:16]}.checkpoint.json"


def load_checkpoint(path: Path, key: CheckpointKey) -> Optional[Checkpoint]:
    """Load with corruption recovery; incompatible parts are discarded with a reason."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "fingerprint" not in data:
            raise ValueError("ساختار نامعتبر")
    except (ValueError, OSError):
        # move the corrupt file aside for audit, never append blindly
        try:
            path.rename(path.with_suffix(".corrupt"))
        except OSError:
            pass
        raise CoreError("checkpoint_corrupt", MESSAGES_FA["checkpoint_corrupt"].format())
    cp = Checkpoint(path=path, data=data)
    ok, diffs = cp.is_valid_for(key)
    if not ok:
        # keep the old file for traceability, but do not reuse any part
        alt = path.with_name(f"{path.stem}.incompatible.{key.short_tag()}.json")
        try:
            if not alt.exists():
                path.rename(alt)
        except OSError:
            pass
        raise CoreError("checkpoint_incompatible", MESSAGES_FA["checkpoint_incompatible"].format(detail=diffs))
    return cp


def write_checkpoint(path: Path, key: CheckpointKey, *, completed: List[int],
                     chunk_results: Dict[str, Any], progress: Dict[str, Any],
                     plan: Optional[Dict[str, Any]] = None) -> Checkpoint:
    data = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "fingerprint": key.fingerprint(),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_chunks": sorted(set(int(i) for i in completed)),
        "chunk_results": chunk_results,
        "progress": progress,
        "chunk_plan": plan,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".ckpt-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return Checkpoint(path=path, data=data)


def delete_checkpoint(path: Path) -> None:
    for p in (path, path.with_suffix(".lock")):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
