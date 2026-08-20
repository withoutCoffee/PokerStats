"""Structured logging setup.

During a large simulation, logging every action would dominate the runtime and
produce gigabytes of noise, so simulation logging is off by default and gated
behind :attr:`Settings.simulation_logging`. Turning it on is how a single
suspicious hand gets investigated.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from app.config import get_settings

__all__ = ["configure_logging", "get_logger", "simulation_logger"]

_CONFIGURED = False


class _CompactFormatter(logging.Formatter):
    """Readable single-line output with the logger name kept short."""

    def format(self, record: logging.LogRecord) -> str:
        record.short_name = record.name.replace("app.", "")
        return super().format(record)


def configure_logging(level: str | int | None = None, *, force: bool = False) -> None:
    """Install the project's logging configuration once."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    settings = get_settings()
    resolved = level if level is not None else settings.log_level

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(
        _CompactFormatter(
            fmt="%(asctime)s %(levelname)-7s %(short_name)-28s %(message)s",
            datefmt="%H:%M:%S",
        )
    )

    root = logging.getLogger("app")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(resolved)
    root.propagate = False

    # The simulation logger is silenced unless explicitly enabled, because it
    # fires once per action across millions of hands.
    simulation = logging.getLogger("app.simulation")
    simulation.setLevel(logging.DEBUG if settings.simulation_logging else logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """A logger under the ``app`` namespace."""
    configure_logging()
    return logging.getLogger(name if name.startswith("app") else f"app.{name}")


def simulation_logger() -> logging.Logger:
    """The high-volume logger used inside hands. Silent unless enabled."""
    return get_logger("app.simulation")


def log_hand(logger: logging.Logger, message: str, **fields: Any) -> None:
    """Log a hand-level event only when simulation logging is switched on."""
    if logger.isEnabledFor(logging.DEBUG):
        detail = " ".join(f"{key}={value}" for key, value in fields.items())
        logger.debug("%s %s", message, detail)
