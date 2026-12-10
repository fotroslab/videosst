"""Rotating, privacy-first logging (section 16).

Rules:
- rotated file handler under <project>/logs/;
- structured message with input hash / model / language / profile / duration /
  chunk count / confidence proxy / elapsed / errors (no paths, no text, no audio);
- private text or audio NEVER goes into logs by default;
- tracebacks are recorded for exceptions; user-facing errors are Persian.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import re
from pathlib import Path
from typing import Any, Dict, Optional

from .config import Config
from .errors import MESSAGES_FA

_LOGGER_NAME = "transcriber"
_FIELDS = ("stage", "input_hash", "model", "revision", "language", "profile", "duration_s",
           "chunks", "confidence_proxy", "elapsed_s", "error_code")


class _JsonishFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = f"{self.formatTime(record, '%Y-%m-%dT%H:%M:%S')} {record.levelname} {record.name}"
        extra = getattr(record, "fields", None)
        msg = record.getMessage()
        if extra:
            safe = {k: extra.get(k) for k in _FIELDS if k in extra}
            base += " " + json.dumps(safe, ensure_ascii=False)
        base += " | " + msg
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


def setup_logging(cfg: Config) -> logging.Logger:
    log_cfg = cfg["logging"]
    logs_dir = cfg.logs_dir()
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO))
    logger.propagate = False
    # idempotent setup
    if logger.handlers:
        return logger
    fh = logging.handlers.RotatingFileHandler(
        logs_dir / "app.log",
        maxBytes=int(log_cfg.get("max_bytes", 5_000_000)),
        backupCount=int(log_cfg.get("backup_count", 5)),
        encoding="utf-8",
    )
    fh.setFormatter(_JsonishFormatter())
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(sh)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME)


def _redact(text: str, cfg: Config) -> str:
    for pat in cfg.get("logging", {}).get("redact_patterns", []) or []:
        try:
            text = re.sub(pat, "***redacted***", text)
        except re.error:
            continue
    return text


def log_event(cfg: Config, stage: str, *, level: int = logging.INFO, msg: str = "",
              error_code: Optional[str] = None, exc_info: bool = False, **fields: Any) -> None:
    logger = get_logger()
    safe_msg = _redact(msg, cfg)
    payload = {"stage": stage, **fields}
    if error_code:
        payload["error_code"] = error_code
    logger.log(level, safe_msg or stage, extra={"fields": payload}, exc_info=exc_info)


def log_exception(cfg: Config, stage: str, exc: BaseException, *, error_code: Optional[str] = None,
                  **fields: Any) -> None:
    logger = get_logger()
    logger.error(_redact(f"{stage}: {type(exc).__name__}: {exc}", cfg),
                 exc_info=(type(exc), exc, exc.__traceback__),
                 extra={"fields": {"stage": stage, "error_code": error_code or "exception", **fields}})


def user_message(code: str, **kw: Any) -> str:
    """Persian user-facing message from the central catalogue (never a traceback)."""
    tpl = MESSAGES_FA.get(code)
    if not tpl:
        return f"خطای داخلی: {code}"
    try:
        return tpl.format(**kw)
    except (KeyError, ValueError):
        return tpl
