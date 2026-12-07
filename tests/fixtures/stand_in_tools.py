"""Stand-ins for tools in the server tests. Module-level, so a worker process can import them by name."""

from __future__ import annotations

import os
import time
from pathlib import Path

from archi_print_prep.config import ArchiError, Deadline
from archi_print_prep.core import ToolOutput


def where() -> ToolOutput:
    """Says which process it ran in."""
    return ToolOutput({"job_id": str(os.getpid())}, f"ran in {os.getpid()}")


def noisy() -> ToolOutput:
    """Prints, from Python and below it, the way libraries sometimes do."""
    print("stray output from Python")
    os.write(1, b"stray output on file descriptor 1\n")
    return ToolOutput({"job_id": "noisy"}, "a clean result")


def stuck(seconds: float = 60.0) -> ToolOutput:
    """One step that no deadline check interrupts, like a long native union."""
    time.sleep(seconds)
    return ToolOutput({"job_id": "stuck"}, "woke up")


def endless(marker: str) -> ToolOutput:
    """Checks its deadline until stopped; leaves a marker file then."""
    deadline = Deadline(60, "endless")
    try:
        while True:
            deadline.check()
            time.sleep(0.01)
    except ArchiError:
        Path(marker).write_text("stopped", encoding="utf-8")
        raise


def broken() -> ToolOutput:
    raise ValueError("boom")


def refused() -> ToolOutput:
    raise ArchiError("Use a smaller area.")
