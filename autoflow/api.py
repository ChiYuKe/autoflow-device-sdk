"""Script submission for callers owning a running Supervisor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .runtime.scripts import Script, read_script
from .runtime.supervisor import Supervisor
from .sdk.testing import Replay

__all__ = ['RunHandle', 'submit', 'Supervisor', 'Replay', 'read_script']


@dataclass(frozen=True, eq=False)
class RunHandle:
    """Single-consumer handle. Keep its supervisor open until wait returns."""

    run_id: str
    _supervisor: Supervisor = field(repr=False)
    _result: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def wait(self, timeout_seconds: float | None = None) -> dict[str, Any]:
        """Return the run or group record. Timeout does not cancel the task."""
        if self._result is not None:
            return self._result
        record = self._supervisor.wait_for(self.run_id, timeout_seconds=timeout_seconds)
        if record is None:
            raise RuntimeError(f'missing result record: {self.run_id}')
        object.__setattr__(self, '_result', record)
        return record

    def cancel(self) -> bool:
        """Request cancellation; False means the ID is no longer active."""
        if self._result is not None:
            return False
        try:
            self._supervisor.cancel(self.run_id)
        except KeyError:
            return False
        return True


def submit(supervisor: Supervisor, script: Script, instances: Sequence[str],
           inputs: Mapping[str, Any] | None = None) -> RunHandle:
    """Submit a validated snapshot without blocking for completion."""
    if isinstance(instances, str):
        raise TypeError('pass a sequence of instance IDs, not a string')
    run_id = supervisor.run_script(script, list(instances), dict(inputs or {}), wait=False)
    return RunHandle(run_id, supervisor)