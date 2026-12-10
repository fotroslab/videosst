"""Audio pipeline: limited streaming copy, streaming sha256, safe probe, extraction,
PCM scanning, silence-based chunk planning, disk estimates and cleanup.

Hard rules implemented here (sections 3.6, 4):
- uploads are copied in bounded chunks, never `getvalue()`-style in one blob;
- size/duration limits are enforced here independently of Streamlit/TOML;
- ffmpeg is always called as an argument array, never through a shell;
- an unknown/uncertain duration is a hard stop, not a blind continuation.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from .config import Config
from .errors import MESSAGES_FA, AudioError, InputRejected

MB = 1024 * 1024


# --------------------------------------------------------------------------- helpers
def ensure_dirs(cfg: Config) -> None:
    """Create project runtime directories (paths validated against project root)."""
    for d in (cfg.temp_dir(), cfg.outputs_dir(), cfg.checkpoints_dir(), cfg.logs_dir(), cfg.models_dir()):
        d.mkdir(parents=True, exist_ok=True)


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def human_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} ساعت و {m} دقیقه"
    if m:
        return f"{m} دقیقه و {s} ثانیه"
    return f"{s} ثانیه"


def _which_ffmpeg(binary: str) -> str:
    """Locate ffmpeg/ffprobe.

    Order: PATH -> <repo>/.local/bin (project-local) -> alongside the executable
    (Windows ".exe" names are handled by shutil/Path automatically).
    """
    found = shutil.which(binary) or shutil.which(binary + ".exe")
    if found:
        return found
    root = Path(__file__).resolve().parent.parent
    # چند مسیر ممکن تا کاربر مجبور به جنگیدن با Explorer / dotfile نباشد
    search_dirs = (
        root / ".local" / "bin",
        root / "bin",
        root / "ffmpeg",
        root,                      # ffmpeg.exe مستقیم کنار app.py
        root / ".local" / "ffmpeg",
    )
    for d in search_dirs:
        for name in (binary, binary + ".exe"):
            candidate = d / name
            if candidate.exists():
                return str(candidate)
    raise AudioError(
        "ffmpeg_missing",
        f"ابزار «{binary}» پیدا نشد. ffmpeg/ffprobe را نصب کنید (packages.txt / apt install ffmpeg) یا در README بخش نصب را ببینید.",
    )


def ffmpeg_bin() -> str:
    return _which_ffmpeg("ffmpeg")


def ffprobe_bin() -> str:
    return _which_ffmpeg("ffprobe")


# --------------------------------------------------------------------------- probe
@dataclass
class MediaInfo:
    path: Path
    size_bytes: int
    duration_s: float
    has_audio: bool
    codec: Optional[str]
    container: Optional[str]
    sample_rate: Optional[int]
    channels: Optional[int]
    bit_rate: Optional[int]

    def to_json(self) -> Dict[str, Any]:
        return {
            "path_name": self.path.name,
            "size_bytes": self.size_bytes,
            "duration_s": round(self.duration_s, 3),
            "codec": self.codec,
            "container": self.container,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_rate": self.bit_rate,
        }


def probe_media(path: str | Path, timeout_s: float = 60.0) -> MediaInfo:
    """ffprobe JSON probe with explicit rejection of broken/unknown cases."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        raise InputRejected("empty_file", MESSAGES_FA["empty_file"])
    cmd = [
        ffprobe_bin(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(p),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                             stdin=subprocess.DEVNULL,
                             encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as e:
        raise AudioError("probe_bad_file", MESSAGES_FA["probe_bad_file"].format(detail="ffprobe timeout")) from e
    if out.returncode != 0:
        detail = (out.stderr or "").strip().splitlines()
        raise AudioError("probe_bad_file", MESSAGES_FA["probe_bad_file"].format(
            detail=detail[-1] if detail else f"ffprobe exit={out.returncode}"))
    import json as _json
    try:
        meta = _json.loads(out.stdout or "{}")
    except ValueError as e:
        raise AudioError("probe_bad_file", MESSAGES_FA["probe_bad_file"].format(detail="JSON نامعتبر")) from e

    streams = meta.get("streams") or []
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio:
        raise InputRejected("probe_no_stream", MESSAGES_FA["probe_no_stream"])
    a = audio[0]
    fmt = meta.get("format") or {}

    dur_raw = fmt.get("duration") or a.get("duration")
    try:
        duration = float(dur_raw)
    except (TypeError, ValueError):
        raise InputRejected(
            "probe_unknown_duration",
            MESSAGES_FA["probe_unknown_duration"].format(detail=f"duration={dur_raw!r}"),
        )
    if not math.isfinite(duration) or duration <= 0:
        raise InputRejected(
            "probe_unknown_duration",
            MESSAGES_FA["probe_unknown_duration"].format(detail=f"duration={dur_raw!r}"),
        )

    codec = a.get("codec_name")
    container = (fmt.get("format_name") or "").split(",")[0] or None
    # Reject truly undecodable combinations early with a clear message
    if codec in (None, "none", "unknown"):
        raise InputRejected("probe_codec", MESSAGES_FA["probe_codec"].format(detail=f"codec={codec!r}"))

    def _int(v: Any) -> Optional[int]:
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    return MediaInfo(
        path=p,
        size_bytes=int(fmt.get("size") or p.stat().st_size),
        duration_s=duration,
        has_audio=True,
        codec=codec,
        container=container,
        sample_rate=_int(a.get("sample_rate")),
        channels=_int(a.get("channels")),
        bit_rate=_int(fmt.get("bit_rate") or a.get("bit_rate")),
    )


# --------------------------------------------------------------------------- limited copy
def sha256_stream_copy(
    src,
    dest: str | Path,
    *,
    max_bytes: int,
    chunk_bytes: int = 8 * MB,
    on_progress=None,
) -> Tuple[str, int]:
    """Copy a file-like object to `dest` in bounded chunks while hashing.

    Never materialises the whole upload in RAM. Raises InputRejected when the
    hard size limit is exceeded mid-stream (partial file is removed).
    Returns (sha256_hex, size_bytes).
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    total = 0
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                block = src.read(chunk_bytes)
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise InputRejected(
                        "limit_size_hard",
                        MESSAGES_FA["limit_size_hard"].format(
                            size_mb=total / MB, max_mb=max_bytes // MB),
                        "limits.max_upload_mb",
                    )
                sha.update(block)
                out.write(block)
                if on_progress:
                    on_progress(total)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if total == 0:
        dest.unlink(missing_ok=True)
        raise InputRejected("empty_file", MESSAGES_FA["empty_file"])
    os.chmod(dest, stat.S_IRUSR | stat.S_IWUSR)  # 0600
    return sha.hexdigest(), total


# --------------------------------------------------------------------------- limits
@dataclass
class LimitDecision:
    status: str                     # "ok" | "warn" | "reject"
    messages_fa: List[str] = field(default_factory=list)
    codes: List[str] = field(default_factory=list)
    keys: List[str] = field(default_factory=list)
    hard_reject: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "codes": self.codes,
            "keys": self.keys,
            "messages_fa": self.messages_fa,
        }


def check_limits(size_bytes: int, duration_s: float, cfg: Config) -> LimitDecision:
    """Section 3.4 semantics.

    warn: size >= warn_mb*MB or duration >= warn_h*3600  (explicit confirmation)
    hard: size >  max_mb*MB or duration >  max_h*3600    (reject before any processing)
    """
    lim = cfg.limits
    mb = int(lim["mb_bytes"])
    size_mb = size_bytes / mb
    dur_h = duration_s / 3600.0

    msgs: List[str] = []
    codes: List[str] = []
    keys: List[str] = []

    if size_bytes > float(lim["max_upload_mb"]) * mb:
        return LimitDecision(
            status="reject", hard_reject=True,
            messages_fa=[MESSAGES_FA["limit_size_hard"].format(size_mb=size_mb, max_mb=lim["max_upload_mb"])],
            codes=["limit_size_hard"], keys=["limits.max_upload_mb"],
        )
    if duration_s > float(lim["max_duration_hours"]) * 3600.0:
        return LimitDecision(
            status="reject", hard_reject=True,
            messages_fa=[MESSAGES_FA["limit_duration_hard"].format(duration_h=dur_h, max_h=lim["max_duration_hours"])],
            codes=["limit_duration_hard"], keys=["limits.max_duration_hours"],
        )

    if size_bytes >= float(lim["warn_upload_mb"]) * mb:
        msgs.append(MESSAGES_FA["limit_size_warn"].format(size_mb=size_mb, warn_mb=lim["warn_upload_mb"]))
        codes.append("limit_size_warn")
        keys.append("limits.warn_upload_mb")
    if duration_s >= float(lim["warn_duration_hours"]) * 3600.0:
        msgs.append(MESSAGES_FA["limit_duration_warn"].format(duration_h=dur_h, warn_h=lim["warn_duration_hours"]))
        codes.append("limit_duration_warn")
        keys.append("limits.warn_duration_hours")

    return LimitDecision(status="warn" if msgs else "ok", messages_fa=msgs, codes=codes, keys=keys)


def estimate_resources(duration_s: float, source_size: int, cfg: Config, models_present: bool) -> Dict[str, Any]:
    """Honest pre-flight estimates. Unknowns are reported as unknown, with reasons."""
    a = cfg["audio"]
    sr = int(a["sample_rate_hz"])
    ch = int(a["channels"])
    fmt = str(a["extract_format"]).lower()
    if fmt == "flac":
        bytes_per_s = sr * ch * 2 * 0.55   # 55% of raw for typical speech FLAC (conservative mid value)
        ext_note = "FLAC ~55% of raw 16-bit PCM (typ. speech)"
    else:
        bytes_per_s = int(a["mp3_bitrate_kbps"]) * 1000 / 8
        ext_note = f"MP3 CBR {a['mp3_bitrate_kbps']} kbps (lossy)"
    extraction_bytes = int(duration_s * bytes_per_s)
    outputs_bytes = int(duration_s * 900)  # txt+srt+json overhead, generous upper bound
    est = {
        "extraction_bytes": extraction_bytes,
        "extraction_note": ext_note,
        "outputs_bytes": outputs_bytes,
        "model_download": None if models_present else "نامشخص تا دریافت مدل (بسته به مدل انتخابی)",
        "peak_memory": "نامشخص تا اولین قطعه" if cfg["models"].get("memory_budget_mb") in (None, 0)
        else f"~{cfg['models']['memory_budget_mb']} MB (memory_budget_mb)",
        "runtime": "نامشخص تا اولین قطعه (ETA فقط بعد از اندازه‌گیری throughput)",
    }
    known = extraction_bytes + outputs_bytes
    safety = float(cfg.storage["disk_safety_factor"])
    est["known_total_bytes"] = int(known * safety)
    est["safety_factor"] = safety
    return est


def assert_disk_space(required_bytes: float, target_dir: str | Path) -> None:
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target).free
    if required_bytes > free:
        raise AudioError(
            "disk_insufficient",
            MESSAGES_FA["disk_insufficient"].format(
                need_gb=required_bytes / (1024 ** 3), free_gb=free / (1024 ** 3)),
            "storage.disk_safety_factor",
        )


# --------------------------------------------------------------------------- extraction
def extract_audio(media: MediaInfo, out_path: str | Path, cfg: Config) -> Path:
    """Extract mono 16 kHz FLAC (default) or MP3 from the media file, on disk."""
    a = cfg["audio"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = str(a["extract_format"]).lower()
    if fmt not in ("flac", "mp3"):
        raise AudioError("extract_failed", MESSAGES_FA["extract_failed"].format(detail=f"extract_format={fmt}"),
                         "audio.extract_format")
    cmd = [
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(media.path),
        "-vn", "-map", "0:a:0",
        "-ac", str(int(a["channels"])), "-ar", str(int(a["sample_rate_hz"])),
        "-threads", str(int(a["ffmpeg_threads"])),
    ]
    if fmt == "flac":
        cmd += ["-c:a", "flac", "-compression_level", "5"]
    else:
        cmd += ["-c:a", "libmp3lame", "-b:a", f"{int(a['mp3_bitrate_kbps'])}k"]
    cmd.append(str(out))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace",
                              timeout=float(a["extract_timeout_s"]), stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        raise AudioError("extract_timeout", MESSAGES_FA["extract_timeout"], "audio.extract_timeout_s") from e
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        tail = [ln for ln in (proc.stderr or "").strip().splitlines() if ln.strip()]
        raise AudioError("extract_failed", MESSAGES_FA["extract_failed"].format(
            detail=tail[-1] if tail else f"ffmpeg exit={proc.returncode}"))
    os.chmod(out, stat.S_IRUSR | stat.S_IWUSR)
    return out


def pcm_stream(
    audio_path: str | Path,
    cfg: Config,
    start_s: Optional[float] = None,
    duration_s: Optional[float] = None,
    block_samples: int = 65536,
) -> Iterator[np.ndarray]:
    """Yield mono float32 PCM blocks decoded by ffmpeg from an on-disk audio file.

    -ss/-t are applied on disk (never decoding the whole file in RAM).
    The generator terminates the ffmpeg process on close/exception.
    """
    a = cfg["audio"]
    sr = int(a["sample_rate_hz"])
    cmd = [ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start_s is not None and start_s > 0:
        cmd += ["-ss", f"{start_s:.3f}"]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += [
        "-i", str(audio_path),
        "-vn", "-map", "0:a:0", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "-acodec", "pcm_s16le", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    assert proc.stdout is not None
    bytes_per_block = block_samples * 2
    try:
        while True:
            raw = proc.stdout.read(bytes_per_block)
            if not raw:
                break
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            yield arr
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass
        err = b""
        try:
            err = proc.stderr.read() if proc.stderr else b""
        except Exception:
            pass
        finally:
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass


# --------------------------------------------------------------------------- scanning
@dataclass
class AudioScan:
    frame_ms: float
    frame_db: np.ndarray           # per-frame RMS in dBFS (float32)
    duration_s: float
    speech_flags: np.ndarray       # bool per frame
    noise_floor_db: Optional[float]
    longest_silence_s: float
    clip_fraction: float
    peak_db: Optional[float]

    def to_json(self) -> Dict[str, Any]:
        fd = self.frame_db
        return {
            "frame_ms": self.frame_ms,
            "duration_s": round(self.duration_s, 3),
            "frames": int(fd.size),
            "rms_dbfs_percentiles": {
                "p10": _r(self._pct(10)), "p50": _r(self._pct(50)), "p90": _r(self._pct(90)),
            },
            "noise_floor_db": _r(self.noise_floor_db),
            "speech_frame_ratio": _r(float(self.speech_flags.mean()) if fd.size else 0.0),
            "longest_silence_s": round(self.longest_silence_s, 2),
            "clip_fraction": round(self.clip_fraction, 6),
            "peak_db": _r(self.peak_db),
        }

    def _pct(self, q: float) -> float:
        if self.frame_db.size == 0:
            return float("nan")
        return float(np.percentile(self.frame_db, q))


def _r(v: Optional[float], nd: int = 2) -> Optional[float]:
    if v is None or not math.isfinite(v):
        return None
    return round(float(v), nd)


def db(x: np.ndarray | float, eps: float = 1e-10) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(x, eps))


def scan_audio(audio_path: str | Path, cfg: Config, *, clip_dbfs: float = -1.0,
               speech_margin_db: float = 12.0) -> AudioScan:
    """Single streaming pass over the extracted audio producing per-frame RMS.

    Also measures clipping fraction from raw samples (no extra pass).
    """
    fr = float(cfg["chunking"]["frame_ms"])
    sr = int(cfg["audio"]["sample_rate_hz"])
    frame_len = max(1, int(round(sr * fr / 1000.0)))
    clip_thresh = 10 ** (clip_dbfs / 20.0)

    sums: List[float] = []
    counts: int = 0
    clipped: int = 0
    total: int = 0
    peak: float = 0.0
    carry = np.zeros(0, dtype=np.float32)

    for block in pcm_stream(audio_path, cfg):
        total += block.size
        clipped += int(np.count_nonzero(np.abs(block) >= clip_thresh))
        peak = max(peak, float(np.max(np.abs(block))))
        buf = np.concatenate((carry, block))
        n_full = buf.size // frame_len
        if n_full:
            usable = buf[: n_full * frame_len].reshape(n_full, frame_len)
            ms = np.mean(usable.astype(np.float64) ** 2, axis=1)
            sums.extend(ms.tolist())
            counts += n_full
        carry = buf[n_full * frame_len:]
    if carry.size:
        sums.append(float(np.mean(carry.astype(np.float64) ** 2)))
    if not sums:
        raise AudioError("extract_failed", MESSAGES_FA["extract_failed"].format(detail="صدای استخراج‌شده خالی است"))

    mean_sq = np.asarray(sums, dtype=np.float64)
    frame_db = (20.0 * np.log10(np.maximum(np.sqrt(mean_sq), 1e-10))).astype(np.float32)
    duration_s = total / float(sr) if total else frame_db.size * fr / 1000.0

    # noise floor: 10th percentile of frames loud enough to matter
    valid = frame_db[frame_db > -90.0]
    noise_floor = float(np.percentile(valid, 10)) if valid.size else None
    gate = float(cfg["classification"]["rms_gate_dbfs"])
    if noise_floor is not None:
        speech_flags = frame_db > max(noise_floor + speech_margin_db, gate)
    else:
        speech_flags = np.zeros(frame_db.shape, dtype=bool)

    longest, run = 0, 0
    for flag in speech_flags:
        if not flag:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    clip_fraction = clipped / total if total else 0.0
    return AudioScan(
        frame_ms=fr,
        frame_db=frame_db,
        duration_s=float(duration_s),
        speech_flags=speech_flags,
        noise_floor_db=noise_floor,
        longest_silence_s=longest * fr / 1000.0,
        clip_fraction=float(clip_fraction),
        peak_db=float(db(peak)) if peak > 0 else None,
    )


# --------------------------------------------------------------------------- chunking
@dataclass
class Chunk:
    index: int
    start_s: float        # decode window start (media time)
    end_s: float          # decode window end (media time)
    own_start_s: float    # ownership interval start (media time)
    own_end_s: float      # ownership interval end (media time)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_json(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "own_start_s": round(self.own_start_s, 3),
            "own_end_s": round(self.own_end_s, 3),
        }


@dataclass
class ChunkPlan:
    chunks: List[Chunk]
    mode: str                    # "silence" | "timestamp"
    reason: str
    warnings: List[str] = field(default_factory=list)
    boundaries_s: List[float] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "reason": self.reason,
            "warnings": self.warnings,
            "boundaries_s": [round(b, 3) for b in self.boundaries_s],
            "chunks": [c.to_json() for c in self.chunks],
        }


def _silence_runs(speech: np.ndarray, frame_ms: float, min_len_frames: int) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    start = None
    for i, is_speech in enumerate(speech):
        if not is_speech:
            if start is None:
                start = i
        else:
            if start is not None and i - start >= min_len_frames:
                runs.append((start, i - 1))
            start = None
    if start is not None and len(speech) - start >= min_len_frames:
        runs.append((start, len(speech) - 1))
    return runs


def plan_chunks(scan: AudioScan, cfg: Config, duration_s: Optional[float] = None) -> ChunkPlan:
    """Choose chunk boundaries on real silence; explicit timestamp fallback otherwise."""
    ch = cfg["chunking"]
    target_s = float(ch["target_minutes"]) * 60.0
    overlap = float(ch["overlap_s"])
    hard_limit = float(ch["hard_cut_limit_s"])
    dur = float(duration_s if duration_s is not None else scan.duration_s)
    frame_ms = scan.frame_ms
    total_frames = int(round(dur * 1000.0 / frame_ms))
    speech = scan.speech_flags
    if speech.size < total_frames:
        speech = np.concatenate([speech, np.zeros(total_frames - speech.size, dtype=bool)])
    else:
        speech = speech[:total_frames]

    min_silence_ms = max(float(ch["min_silence_link_ms"]),
                         float(cfg["profiles"]["clean_slow"]["vad"]["min_silence_duration_ms"]) * 0.25)
    min_len_frames = max(1, int(round(min_silence_ms / frame_ms)))
    runs = _silence_runs(speech, frame_ms, min_len_frames)
    # midpoint (in frames) of each silence run for candidate boundaries
    mids = [((a + b) // 2) for a, b in runs]

    warnings: List[str] = []
    boundaries_frames: List[int] = [0]
    cursor = 0
    mode = "silence"
    reason_parts: List[str] = []
    search_window = min(target_s, 120.0)
    while dur - (cursor * frame_ms / 1000.0) > target_s:
        desired = cursor + int(round(target_s * 1000.0 / frame_ms))
        lo = desired - int(round(search_window * 1000.0 / frame_ms))
        hi = desired + int(round(search_window * 1000.0 / frame_ms))
        cand = [m for m in mids if lo <= m <= hi and m > cursor]
        if cand:
            chosen = min(cand, key=lambda m: abs(m - desired))
            reason_parts.append(f"مرز سکوت نزدیک {chosen * frame_ms / 1000.0:.1f}s")
        else:
            chosen = desired
            mode = "timestamp"
            warnings.append(
                f"در بازه هدف ({target_s / 60:.0f} دقیقه) سکوت مناسب پیدا نشد؛ برش اجباری در "
                f"{desired * frame_ms / 1000.0:.1f}s اعمال شد و segmentation_mode=timestamp ثبت شد."
            )
        # enforce hard cut limit
        max_frames = int(round(hard_limit * 1000.0 / frame_ms))
        if chosen - cursor > max_frames:
            chosen = cursor + max_frames
            warnings.append(f"طول چانک به سقف fallback ({hard_limit:.0f}s) محدود شد.")
        boundaries_frames.append(chosen)
        cursor = chosen

    boundaries_frames.append(total_frames)
    boundaries_s = [f * frame_ms / 1000.0 for f in boundaries_frames]

    chunks: List[Chunk] = []
    for i in range(len(boundaries_s) - 1):
        b0, b1 = boundaries_s[i], boundaries_s[i + 1]
        own_start = 0.0 if i == 0 else b0
        own_end = min(dur, b1) if i < len(boundaries_s) - 2 else dur
        start = max(0.0, b0 - overlap)
        end = min(dur, b1 + overlap)
        chunks.append(Chunk(index=i, start_s=start, end_s=end, own_start_s=own_start, own_end_s=own_end))

    if not reason_parts:
        reason_parts.append("طول فایل کمتر از هدف چانک است؛ یک چانک کامل.")
    reason = "; ".join(reason_parts[:6]) + (" ..." if len(reason_parts) > 6 else "")
    return ChunkPlan(chunks=chunks, mode=mode, reason=reason, warnings=warnings, boundaries_s=boundaries_s)


# --------------------------------------------------------------------------- workspace
class Workspace:
    """Temporary, 0600 workspace for one input hash. try/finally cleanup.

    Artifacts needed for resume (extracted audio, checkpoints) are preserved
    according to storage.checkpoint_retention, and documented in README.
    """

    def __init__(self, cfg: Config, input_hash: str) -> None:
        self.cfg = cfg
        self.input_hash = input_hash[:16]
        base = cfg.temp_dir()
        base.mkdir(parents=True, exist_ok=True)
        self.root = base / f"{self.input_hash}-{uuid.uuid4().hex[:8]}"
        self.root.mkdir(parents=True, exist_ok=False)
        os.chmod(self.root, 0o700)

    def path(self, name: str) -> Path:
        return self.root / name

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()


def write_bytes_atomic(path: str | Path, data: bytes) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    import json
    return write_bytes_atomic(path, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))


def wait_for_file_growth(path: Path, expected_min: int, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if path.exists() and path.stat().st_size >= expected_min:
            return True
        time.sleep(0.05)
    return path.exists() and path.stat().st_size >= expected_min
