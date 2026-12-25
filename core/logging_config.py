"""Application logging configuration (console + rotating file)."""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

_configured = False


def setup_logging(log_dir: str | Path | None = None, level: str | None = None) -> logging.Logger:
    """Configure the 'wingopt' logger once. Safe to call repeatedly."""
    global _configured
    logger = logging.getLogger("wingopt")
    if _configured:
        return logger

    level_name = (level or os.environ.get("WINGOPT_LOG", "INFO")).upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_dir is None:
        log_dir = Path(__file__).resolve().parent.parent / "data" / "logs"
    try:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "wingopt.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(file_handler)
    except OSError:
        # Read-only filesystem: console logging only.
        pass

    logger.propagate = False
    _configured = True
    return logger


def get_logger(name: str = "wingopt") -> logging.Logger:
    if not name.startswith("wingopt"):
        name = f"wingopt.{name}"
    return logging.getLogger(name)
