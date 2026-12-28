"""Per-run event streams."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any


class RunEventWriter:
    """Truncate-once JSONL stream for per-step run events and optional images.

    The first write opens the file in "w" mode so each run starts with a clean
    stream; later lines are appended. Consumers (e.g. the VS Code extension)
    tail this file and watch for the run_started marker.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._started = False
        self._lock = threading.Lock()

    def write(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            if not self._started:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            mode = "w" if not self._started else "a"
            with self.path.open(mode, encoding="utf-8", newline="\n") as stream:
                stream.write(line)
            self._started = True
