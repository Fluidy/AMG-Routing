"""Tiny progress-message helpers for long-running experiment scripts."""

from __future__ import annotations


def progress(tag: str, message: str, *, flush: bool = True) -> None:
    """Print one tagged progress line without introducing logging config."""
    print(f"[{tag}] {message}", flush=flush)


def info(message: str, *, flush: bool = True) -> None:
    progress("INFO", message, flush=flush)


def ok(message: str, *, flush: bool = True) -> None:
    progress("OK", message, flush=flush)


def warn(message: str, *, flush: bool = True) -> None:
    progress("WARN", message, flush=flush)


def launch(message: str, *, flush: bool = True) -> None:
    progress("LAUNCH", message, flush=flush)


def done(message: str, *, flush: bool = True) -> None:
    progress("DONE", message, flush=flush)


def heartbeat(message: str, *, flush: bool = True) -> None:
    progress("HEARTBEAT", message, flush=flush)
