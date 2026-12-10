"""Optional local denoising (section 8).

Default method: a light spectral gate implemented with numpy/ffmpeg-free DSP.
- operates on the extracted 16 kHz mono audio directly (numpy),
- writes a denoised WAV beside the extraction (never replaces the original),
- records method + version in the JSON output,
- makes NO claim of quality improvement: section 8 requires A/B measurement on a
  noisy corpus; until then README/UI say "بهبود اندازه‌گیری نشده".
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .config import Config

METHOD_VERSION = {"spectral_gate": "1.0"}


@dataclass
class DenoiseInfo:
    enabled: bool
    method: Optional[str]
    version: Optional[str]
    output_path: Optional[str]
    claim: str = "بهبود کیفیت اندازه‌گیری نشده است (نیازمند A/B روی مجموعه نویزی)."

    def to_json(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "method": self.method,
            "version": self.version,
            "claim": self.claim,
        }


def _denoise_array(x: np.ndarray, sr: int, cfg: Dict[str, Any]) -> np.ndarray:
    """Light STFT spectral gate. Pure numpy - no torch, no network."""
    sp = cfg["spectral"]
    n_fft = int(sp["n_fft"])
    hop = int(sp["hop_length"])
    pct = float(sp["noise_percentile"])
    reduction_db = float(sp["reduction_db"])
    smooth = max(1, int(sp["smoothing_frames"]))
    if x.size < n_fft * 4:
        return x
    window = np.hanning(n_fft).astype(np.float32)
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad + n_fft), mode="reflect")
    frames = 1 + (xp.size - n_fft) // hop
    spec = np.empty((frames, n_fft // 2 + 1), dtype=np.complex64)
    for i in range(frames):
        seg = xp[i * hop: i * hop + n_fft] * window
        spec[i] = np.fft.rfft(seg)
    mag = np.abs(spec)
    # noise floor per bin = low percentile across time
    floor = np.percentile(mag, pct, axis=0, keepdims=True)
    # smoothed gain mask with floor gain
    floor_gain = 10 ** (-reduction_db / 20.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(mag > 0, 1.0 - floor / np.maximum(mag, 1e-10), 1.0)
    gain = np.clip(gain, floor_gain, 1.0).astype(np.float32)
    if smooth > 1:
        k = np.ones(smooth, dtype=np.float32) / smooth
        gain = np.apply_along_axis(lambda col: np.convolve(col, k, mode="same"), 0, gain)
    spec_dn = spec * gain
    out = np.zeros(xp.size, dtype=np.float32)
    for i in range(frames):
        seg = np.fft.irfft(spec_dn[i], n=n_fft).astype(np.float32) * window
        out[i * hop: i * hop + n_fft] += seg
    # overlap-add normalization for hanning hop=n_fft/4
    norm = np.zeros(xp.size, dtype=np.float32)
    for i in range(frames):
        norm[i * hop: i * hop + n_fft] += window ** 2
    out = out / np.maximum(norm, 1e-3)
    return out[pad: pad + x.size]


def denoise_wav(src_wav: str | Path, out_wav: str | Path, cfg: Config) -> DenoiseInfo:
    """Denoise an extracted 16-bit mono WAV; returns provenance info."""
    dc = cfg["denoise"]
    method = str(dc.get("method", "spectral_gate"))
    if method != "spectral_gate":
        raise ValueError(f"روش حذف نویز «{method}» پشتیبانی نمی‌شود (denoise.method).")
    with wave.open(str(src_wav), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("حذف نویز فقط روی WAV مونو 16 بیتی اجرا می‌شود.")
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    y = _denoise_array(x, sr, dc)
    y16 = np.clip(y * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y16.tobytes())
    return DenoiseInfo(enabled=True, method=method, version=METHOD_VERSION.get(method), output_path=str(out_wav))


def prepare_denoised(extracted_path: str | Path, work_dir: str | Path, cfg: Config) -> Optional[Path]:
    """If profile requires denoise, produce a 16-bit WAV version for decoding."""
    if cfg["audio"]["extract_format"] != "wav":
        # decode FLAC/MP3 -> WAV via ffmpeg first, then gate
        from .audio import ffmpeg_bin
        import subprocess
        wav_path = Path(work_dir) / "denoise_src.wav"
        cmd = [ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(extracted_path), "-ac", "1", "-ar", str(cfg["audio"]["sample_rate_hz"]),
               "-c:a", "pcm_s16le", str(wav_path)]
        subprocess.run(cmd, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    else:
        wav_path = Path(extracted_path)
    out = Path(work_dir) / "denoised.wav"
    denoise_wav(wav_path, out, cfg)
    return out
