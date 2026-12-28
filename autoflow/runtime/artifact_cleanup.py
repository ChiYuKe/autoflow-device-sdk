"""Prune only completed runs and their owned outputs."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .artifact_paths import run_artifact_dir

KEEP_LATEST_RUNS = 15
TERMINAL_STATUSES = {"succeeded", "failed", "cancelled", "interrupted"}
COUNTERS = ("run_records", "event_logs", "temporary_inputs", "failure_dirs", "smoke_dirs", "scratch_images")


def _timestamp(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError):
        return None



def _linked(path: Path) -> bool:
    return path.is_symlink() or getattr(path, 'is_junction', lambda: False)()


def _remove_file(path: Path, root: Path) -> bool:
    try:
        if not path.exists() or _linked(path) or path.resolve().parent != root.resolve():
            return False
        path.unlink(missing_ok=True)
        return True
    except (OSError, RuntimeError):
        return False


def _remove_directory(path: Path, root: Path) -> bool:
    try:
        if not path.exists() or _linked(path) or path.resolve().parent != root.resolve():
            return False
        shutil.rmtree(path)
        return True
    except (OSError, RuntimeError):
        return False


def cleanup_artifacts(
    artifact_dir: Path, *,
    output_path: Callable[[Path, str, str], Path] = run_artifact_dir,
    legacy_flat: bool = False,
) -> dict[str, int]:
    counts = dict.fromkeys(COUNTERS, 0)
    if _linked(artifact_dir) or not artifact_dir.is_dir():
        return counts
    root = artifact_dir.resolve()
    runs = root / 'runs'
    if _linked(runs) or not runs.is_dir():
        return counts
    records: list[tuple[float, Path, str | None]] = []
    streams: dict[Path, set[Path]] = {}
    instances: set[Path] = set()
    for path in runs.glob('*.json'):
        if _linked(path) or not path.is_file() or path.stem in ('', '.', '..'):
            continue
        try:
            data = json.loads(path.read_text(encoding='utf8'))
            if not isinstance(data, dict):
                continue
            instance = data.get('instance_id')
            if isinstance(instance, str) and instance:
                instances.add(output_path(root, instance, path.stem).parent)
            else:
                instance = None
            details = data.get('details')
            event = details.get('events_file') if isinstance(details, dict) else None
            if isinstance(event, str) and event:
                stream = root / event
                if stream.parent == runs and stream.suffix == '.jsonl':
                    streams.setdefault(stream, set()).add(path)
            if not isinstance(data.get('status'), str) or data['status'] not in TERMINAL_STATUSES:
                continue
            if instance is None:
                if data.get('group_id') != path.stem or not isinstance(data.get('runs'), list):
                    continue
            elif data.get('run_id') != path.stem and not (
                legacy_flat and 'run_id' not in data and path.stem.startswith(('run-', 'script-', 'workflow-'))
            ):
                continue
            stamp = _timestamp(data.get('finished_at') or data.get('created_at'))
            records.append((path.stat().st_mtime if stamp is None else stamp, path, instance))
        except (OSError, ValueError, RuntimeError):
            continue
    if len(records) <= KEEP_LATEST_RUNS:
        return counts
    cutoff = sorted((stamp for stamp, _, _ in records), reverse=True)[KEEP_LATEST_RUNS - 1]
    removed: set[Path] = set()
    for stamp, path, instance in records:
        if stamp >= cutoff or not _remove_file(path, runs):
            continue
        removed.add(path)
        counts['run_records'] += 1
        if legacy_flat and path.stem.startswith(('run-', 'script-', 'workflow-')) and root / path.stem not in instances:
            counts['failure_dirs'] += int(_remove_directory(root / path.stem, root))
        if instance is not None:
            output = output_path(root, instance, path.stem)
            if output.parent.parent == root and not _linked(output.parent) and output.name == path.stem:
                counts['failure_dirs'] += int(_remove_directory(output, output.parent))
    for stream, owners in streams.items():
        if owners <= removed and stream.name.startswith('events-'):
            counts['event_logs'] += int(_remove_file(stream, runs))
    return counts
