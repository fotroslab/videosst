"""Configuration loading, validation and snapshots.

Design rules:
- config.yaml is the single source of truth for every user-facing node.
- Unknown keys are an ERROR by default (policy: reject, documented in README).
- Errors are Persian, actionable, and name the exact key path.
- The resolved snapshot redacts any value matched by logging.redact_patterns.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import yaml

from .errors import ConfigInvalid, MESSAGES_FA

# Backwards-compatible aliases (documented): ConfigError == ConfigInvalid
ConfigError = ConfigInvalid

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"
PROFILE_NAMES = ("clean_slow", "clean_fast", "noisy", "unknown")
BACKENDS = ("faster-whisper", "transformers")

_EXT_RE = re.compile(r"^[a-z0-9]{1,6}$")


# --------------------------------------------------------------------------- paths
def project_path(value: str, *, allow_outside: bool = False, cfg: Optional["Config"] = None) -> Path:
    """Resolve a config path against the project root and refuse escapes."""
    p = Path(os.path.expanduser(str(value)))
    if not p.is_absolute():
        p = REPO_ROOT / p
    p = p.resolve()
    if not allow_outside and REPO_ROOT not in p.parents and p != REPO_ROOT:
        raise ConfigInvalid(
            "config_path_escape",
            f"مسیر «{value}» خارج از ریشه پروژه است و مجاز نیست (storage.allow_outputs_outside_project=false).",
            "storage.allow_outputs_outside_project",
        )
    return p


def _cfg_path(cfg: "Config", key: str) -> Path:
    allow = bool(cfg.storage.get("allow_outputs_outside_project", False))
    return project_path(cfg.storage[key], allow_outside=allow)


# --------------------------------------------------------------------------- wrapper
class Config:
    """Thin wrapper around the validated dict tree."""

    def __init__(self, data: Dict[str, Any], path: Optional[Path] = None) -> None:
        self._data = data
        self.path = path

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    @property
    def limits(self) -> Dict[str, Any]:
        return self._data["limits"]

    @property
    def storage(self) -> Dict[str, Any]:
        return self._data["storage"]

    def temp_dir(self) -> Path:
        return _cfg_path(self, "temp_dir")

    def outputs_dir(self) -> Path:
        return _cfg_path(self, "outputs_dir")

    def checkpoints_dir(self) -> Path:
        return _cfg_path(self, "checkpoints_dir")

    def models_dir(self) -> Path:
        return _cfg_path(self, "models_dir")

    def logs_dir(self) -> Path:
        return _cfg_path(self, "logs_dir")

    def profile(self, name: str) -> Dict[str, Any]:
        if name not in PROFILE_NAMES:
            raise ConfigInvalid(
                "config_profile_unknown",
                MESSAGES_FA["config_profile_unknown"].format(name=name, allowed=", ".join(PROFILE_NAMES)),
                "profiles",
            )
        return self._data["profiles"][name]

    def model(self, which: str) -> Dict[str, Any]:
        if which not in ("persian_candidate", "safety_candidate"):
            raise ConfigInvalid("config_model_alias", f"مدل «{which}» شناخته نمی‌شود.", "models")
        return self._data["models"][which]


def _deep_merge(base: Dict[str, Any], overrides: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        keypath = f"{prefix}{k}"
        if isinstance(v, Mapping):
            if k not in out or not isinstance(out[k], Mapping):
                raise ConfigInvalid("config_key",
                                    MESSAGES_FA["config_key"].format(key=keypath, detail="کلید والد وجود ندارد"),
                                    keypath)
            out[k] = _deep_merge(dict(out[k]), v, keypath + ".")
        else:
            if k not in out:
                out[k] = v  # validated against the registry later (unknown -> error)
            else:
                out[k] = v
    return out


# --------------------------------------------------------------------------- validation
def _err(key: str, detail: str) -> ConfigInvalid:
    return ConfigInvalid("config_key", MESSAGES_FA["config_key"].format(key=key, detail=detail), key)


def _require_range(key: str, value: float, lo: Optional[float], hi: Optional[float]) -> None:
    if lo is not None and value < lo:
        raise _err(key, f"کمتر از حد مجاز {lo}")
    if hi is not None and value > hi:
        raise _err(key, f"بیشتر از حد مجاز {hi}")


_REQUIRED_TOP = (
    "version", "limits", "audio", "models", "profiles", "classification", "pilot",
    "chunking", "language", "guards", "denoise", "diarization", "alignment",
    "persian", "storage", "logging", "ui",
)

# Complete key registry - unknown keys are rejected.
_KEY_TREE: Dict[str, Sequence[str]] = {
    "version": (),
    "limits": ("allowed_extensions", "max_upload_mb", "max_duration_hours", "warn_upload_mb",
               "warn_duration_hours", "mb_bytes", "streamlit_overflow_mb"),
    "audio": ("extract_format", "mp3_bitrate_kbps", "sample_rate_hz", "channels", "copy_chunk_bytes",
              "probe_timeout_s", "extract_timeout_s", "chunk_write_timeout_s", "ffmpeg_threads"),
    "models": ("persian_candidate", "safety_candidate", "cache_dir", "device", "compute_type_cpu",
               "compute_type_gpu", "memory_budget_mb"),
    "models.persian_candidate": ("name", "revision", "backend"),
    "models.safety_candidate": ("name", "revision", "backend"),
    "profiles": PROFILE_NAMES,
    "profiles.clean_slow": ("model_preference", "vad", "decode", "merge", "denoise"),
    "profiles.clean_slow.vad": ("enabled", "threshold", "min_silence_duration_ms", "speech_pad_ms",
                                 "onset", "offset"),
    "profiles.clean_slow.decode": ("beam_size", "best_of", "temperature", "condition_on_previous_text",
                                    "temperature_fallback", "compression_ratio_threshold",
                                    "no_speech_threshold"),
    "profiles.clean_slow.merge": ("max_gap_s",),
    "profiles.clean_slow.denoise": ("enabled",),
    "classification": ("window_s", "windows", "seed", "rms_gate_dbfs", "speech_floor_margin_db",
                        "clipping_dbfs", "noisy_noisefloor_dbfs", "quiet_noisefloor_dbfs",
                        "confidence_min_margin", "speech_rate_slow_wps"),
    "pilot": ("duration_s", "policy", "seed", "persian_margin"),
    "chunking": ("target_minutes", "overlap_s", "frame_ms", "min_silence_link_ms", "hard_cut_limit_s"),
    "language": ("mode", "sample_prefix_s", "sample_windows", "window_s", "seed", "lock_margin",
                  "mixed_secondary_pass", "mixed_max_segments"),
    "guards": ("compression_ratio_threshold", "no_speech_threshold", "unique_ratio_min",
                "repeated_ngram_fraction_max", "ngram_n", "min_tokens_for_ratio",
                "silence_overlap_ratio", "latin_on_silence"),
    "denoise": ("method", "version", "spectral"),
    "denoise.spectral": ("n_fft", "hop_length", "noise_percentile", "reduction_db", "smoothing_frames"),
    "diarization": ("enabled", "method", "model", "hf_token_env", "tie_policy", "unverified_label"),
    "alignment": ("enabled", "method", "min_word_count_for_drift_check"),
    "persian": ("normalization", "fix_arabic_chars", "digits_to_persian", "zwnj_rules",
                 "punctuation_spacing", "collapse_stutter", "stutter_max_token_len"),
    "storage": ("temp_dir", "outputs_dir", "checkpoints_dir", "models_dir", "logs_dir",
                 "checkpoint_retention", "disk_safety_factor", "allow_outputs_outside_project"),
    "logging": ("level", "max_bytes", "backup_count", "redact_patterns"),
    "ui": ("title", "font_file", "max_history_items"),
}
for _p in ("clean_fast", "noisy", "unknown"):
    for _sub in ("vad", "decode", "merge", "denoise"):
        _KEY_TREE[f"profiles.{_p}.{_sub}"] = _KEY_TREE[f"profiles.clean_slow.{_sub}"]
    _KEY_TREE[f"profiles.{_p}"] = _KEY_TREE["profiles.clean_slow"]


def _check_unknown(tree: Mapping[str, Any], registry: Mapping[str, Sequence[str]]) -> None:
    """Walk the config with the registry and reject any key not declared."""
    for top_key, top_val in tree.items():
        if top_key not in registry:
            raise ConfigInvalid("config_unknown_key",
                                MESSAGES_FA["config_unknown_key"].format(key=top_key, policy="سیاست پیش‌فرض: رد فایل."),
                                top_key)
        if isinstance(top_val, Mapping):
            children = registry.get(top_key)
            if children is None:
                continue
            for child_key, child_val in top_val.items():
                if child_key not in children:
                    full = f"{top_key}.{child_key}"
                    raise ConfigInvalid("config_unknown_key",
                                        MESSAGES_FA["config_unknown_key"].format(key=full, policy="سیاست پیش‌فرض: رد فایل."),
                                        full)
                if isinstance(child_val, Mapping):
                    sub_children = registry.get(f"{top_key}.{child_key}")
                    if sub_children is None:
                        raise ConfigInvalid("config_unknown_key",
                                            MESSAGES_FA["config_unknown_key"].format(
                                                key=f"{top_key}.{child_key}",
                                                policy="سیاست پیش‌فرض: رد فایل."),
                                            f"{top_key}.{child_key}")
                    for leaf_key in child_val.keys():
                        if leaf_key not in sub_children:
                            full = f"{top_key}.{child_key}.{leaf_key}"
                            raise ConfigInvalid("config_unknown_key",
                                                MESSAGES_FA["config_unknown_key"].format(
                                                    key=full, policy="سیاست پیش‌فرض: رد فایل."), full)


def _check_unknown_recursive(tree: Mapping[str, Any], registry: Mapping[str, Sequence[str]],
                             prefix: str = "") -> None:
    """Strict registry walk with full dotted paths and full coverage of depth-3 nodes."""
    for key, value in tree.items():
        full = f"{prefix}{key}"
        if prefix == "":
            if key not in registry:
                raise ConfigInvalid("config_unknown_key",
                                    MESSAGES_FA["config_unknown_key"].format(key=full, policy="سیاست پیش‌فرض: رد فایل."),
                                    full)
        else:
            siblings = registry.get(prefix.rstrip("."))
            if siblings is None or key not in siblings:
                raise ConfigInvalid("config_unknown_key",
                                    MESSAGES_FA["config_unknown_key"].format(key=full, policy="سیاست پیش‌فرض: رد فایل."),
                                    full)
        if isinstance(value, Mapping):
            children = registry.get(full)
            if children is None and value:
                raise ConfigInvalid("config_unknown_key",
                                    MESSAGES_FA["config_unknown_key"].format(key=full, policy="سیاست پیش‌فرض: رد فایل."),
                                    full)
            _check_unknown_recursive(value, registry, prefix=full + ".")


def validate_config(data: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ConfigInvalid("config_yaml", "ریشه فایل پیکربندی باید نگاشت باشد.", "")
    for top in _REQUIRED_TOP:
        if top not in data:
            raise ConfigInvalid("config_key",
                                MESSAGES_FA["config_key"].format(key=top, detail="کلید الزامی موجود نیست"), top)
    _check_unknown_recursive(data, _KEY_TREE)
    if int(data["version"]) != 1:
        raise _err("version", "فقط نسخه ۱ پشتیبانی می‌شود")

    lim = data["limits"]
    if not (float(lim["warn_upload_mb"]) < float(lim["max_upload_mb"])):
        raise ConfigInvalid(
            "config_warn_ge_max",
            MESSAGES_FA["config_warn_ge_max"].format(warn_key="limits.warn_upload_mb", warn=lim["warn_upload_mb"],
                                                     max_key="limits.max_upload_mb", max=lim["max_upload_mb"]),
            "limits.warn_upload_mb")
    if not (float(lim["warn_duration_hours"]) < float(lim["max_duration_hours"])):
        raise ConfigInvalid(
            "config_warn_ge_max",
            MESSAGES_FA["config_warn_ge_max"].format(warn_key="limits.warn_duration_hours",
                                                     warn=lim["warn_duration_hours"],
                                                     max_key="limits.max_duration_hours",
                                                     max=lim["max_duration_hours"]),
            "limits.warn_duration_hours")
    if int(lim["mb_bytes"]) != 1048576:
        raise _err("limits.mb_bytes", "واحد MB باید دقیقاً 1048576 بایت باشد (قرارداد پروژه)")
    exts = lim["allowed_extensions"]
    if not isinstance(exts, list) or not exts:
        raise _err("limits.allowed_extensions", "فهرست خالی مجاز نیست")
    for e in exts:
        if not isinstance(e, str) or not _EXT_RE.match(e.lower()):
            raise ConfigInvalid("config_ext", MESSAGES_FA["config_ext"].format(ext=e), "limits.allowed_extensions")

    if str(data["audio"]["extract_format"]).lower() not in ("flac", "mp3", "wav"):
        raise _err("audio.extract_format", "فقط flac، mp3 یا wav")
    if int(data["audio"]["channels"]) not in (1, 2):
        raise _err("audio.channels", "فقط 1 یا 2")

    for which in ("persian_candidate", "safety_candidate"):
        m = data["models"][which]
        if not isinstance(m, Mapping) or not m.get("name") or not m.get("revision"):
            raise _err(f"models.{which}", "name و revision الزامی‌اند")
        if m.get("backend") not in BACKENDS:
            raise ConfigInvalid("config_backend",
                                MESSAGES_FA["config_backend"].format(backend=m.get("backend"), name=m.get("name")),
                                f"models.{which}.backend")
    if data["models"].get("device") not in ("auto", "cpu", "cuda"):
        raise _err("models.device", "auto | cpu | cuda")

    for pname in PROFILE_NAMES:
        p = data["profiles"].get(pname)
        if not isinstance(p, Mapping):
            raise _err(f"profiles.{pname}", "پروفایل ناقص است")
        if p.get("model_preference") not in ("persian_first", "safety"):
            raise _err(f"profiles.{pname}.model_preference", "persian_first | safety")
        vad = p["vad"]
        _require_range(f"profiles.{pname}.vad.threshold", float(vad["threshold"]), 0.0, 1.0)
        _require_range(f"profiles.{pname}.vad.min_silence_duration_ms", float(vad["min_silence_duration_ms"]), 0, 60000)
        _require_range(f"profiles.{pname}.vad.speech_pad_ms", float(vad["speech_pad_ms"]), 0, 60000)
        dec = p["decode"]
        _require_range(f"profiles.{pname}.decode.temperature", float(dec["temperature"]), 0.0, 1.0)
        if int(dec["beam_size"]) < 1:
            raise _err(f"profiles.{pname}.decode.beam_size", "حداقل ۱")
        if int(dec["best_of"]) < 1:
            raise _err(f"profiles.{pname}.decode.best_of", "حداقل ۱")
        _require_range(f"profiles.{pname}.merge.max_gap_s", float(p["merge"]["max_gap_s"]), 0.0, 60.0)

    lang = data["language"]
    if lang.get("mode") not in ("auto", "fa", "en"):
        raise _err("language.mode", "auto | fa | en")
    for key in ("sample_prefix_s", "sample_windows", "window_s"):
        _require_range(f"language.{key}", float(lang[key]), 1, 3600)

    g = data["guards"]
    _require_range("guards.unique_ratio_min", float(g["unique_ratio_min"]), 0.0, 1.0)
    _require_range("guards.repeated_ngram_fraction_max", float(g["repeated_ngram_fraction_max"]), 0.0, 1.0)
    if int(g["min_tokens_for_ratio"]) < 1:
        raise _err("guards.min_tokens_for_ratio", "حداقل ۱")
    if g.get("latin_on_silence") not in ("suppress", "review"):
        raise _err("guards.latin_on_silence", "suppress | review")

    st_cfg = data["storage"]
    if st_cfg.get("checkpoint_retention") not in ("keep", "delete_on_success"):
        raise _err("storage.checkpoint_retention", "keep | delete_on_success")
    _require_range("storage.disk_safety_factor", float(st_cfg["disk_safety_factor"]), 1.0, 10.0)

    _require_range("classification.confidence_min_margin",
                   float(data["classification"]["confidence_min_margin"]), 0.0, 10.0)
    _require_range("pilot.duration_s", float(data["pilot"]["duration_s"]), 5.0, 3600.0)
    _require_range("chunking.target_minutes", float(data["chunking"]["target_minutes"]), 0.5, 120.0)
    _require_range("chunking.overlap_s", float(data["chunking"]["overlap_s"]), 0.0, 60.0)
    return dict(data)


def load_config(
    path: Optional[str | Path] = None,
    overrides: Optional[Sequence[str]] = None,
    override_tree: Optional[Mapping[str, Any]] = None,
) -> Config:
    cpath = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cpath.exists():
        raise ConfigInvalid("config_missing", MESSAGES_FA["config_missing"].format(path=str(cpath)), "")
    try:
        raw = yaml.safe_load(cpath.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigInvalid("config_yaml", MESSAGES_FA["config_yaml"].format(detail=str(e), path=str(cpath)), "") from e
    if raw is None:
        raise ConfigInvalid("config_yaml", "فایل پیکربندی خالی است.", str(cpath))

    data = dict(raw)
    if override_tree:
        data = _deep_merge(data, override_tree)
    if overrides:
        for item in overrides:
            if "=" not in item:
                raise _err(item, "قالب override باید key=value باشد")
            key, _, val = item.partition("=")
            try:
                parsed = yaml.safe_load(val)
            except yaml.YAMLError:
                parsed = val
            tree: Dict[str, Any] = {}
            node = tree
            parts = key.strip().split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = parsed
            data = _deep_merge(data, tree)

    validate_config(data)
    return Config(data, cpath)


# --------------------------------------------------------------------------- snapshot
_SECRET_RE = re.compile(r"(token|secret|password|api[_-]?key)", re.IGNORECASE)


def _redact(value: Any, patterns: Sequence[str], key: str = "") -> Any:
    if isinstance(value, Mapping):
        return {k: _redact(v, patterns, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, patterns, key) for v in value]
    if isinstance(value, str):
        if _SECRET_RE.search(key):
            return "***redacted***"
        for pat in patterns:
            try:
                value = re.sub(pat, "***redacted***", value)
            except re.error:
                continue
    return value


def resolved_snapshot(cfg: Config) -> Dict[str, Any]:
    pats = list(cfg.get("logging", {}).get("redact_patterns", []))
    return _redact(cfg.to_dict(), pats)


def config_hash(cfg: Config) -> str:
    snap = resolved_snapshot(cfg)
    payload = json.dumps(snap, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def save_config_atomic(cfg: Config, target: Optional[str | Path] = None) -> Path:
    """Persist a validated config back to YAML atomically (tmp + fsync + rename)."""
    data = cfg.to_dict()
    validate_config(data)  # never write an invalid file
    path = Path(target) if target else (cfg.path or DEFAULT_CONFIG_PATH)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".config-", suffix=".yaml.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path
