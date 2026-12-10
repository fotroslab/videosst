"""Core package: pure Python, no UI-framework imports (enforced by tests).

Public API:
    load_config, Config, ConfigError, save_config_atomic
    check_limits, LimitDecision
    Transcriber, TranscriptionResult
"""

from .config import (  # noqa: F401
    Config,
    ConfigError,
    config_hash,
    load_config,
    resolved_snapshot,
    save_config_atomic,
)
from .audio import LimitDecision, check_limits  # noqa: F401
from .transcribe import Transcriber, TranscriptionResult  # noqa: F401

__all__ = [
    "Config",
    "ConfigError",
    "config_hash",
    "load_config",
    "resolved_snapshot",
    "save_config_atomic",
    "LimitDecision",
    "check_limits",
    "Transcriber",
    "TranscriptionResult",
]
