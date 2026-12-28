"""Coordinate local recovery locks and per-user device ownership."""

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from ..config.model import InstanceConfig
from ..devices.lock import InstanceLock


class DeviceGuard:
    def __init__(self, local_dir: Path, instance: InstanceConfig) -> None:
        self.local = InstanceLock(local_dir, instance.id)
        shared = Path.home() / '.autoflow' / 'locks'
        keys = set()
        if instance.backend == 'mumu':
            keys.add(f'mumu:{instance.mumu_index}')
        if instance.adb_serial:
            keys.add(f'adb:{instance.adb_serial.strip()}')
        self.devices = [InstanceLock(shared, sha256(key.encode()).hexdigest()) for key in sorted(keys)]
        self._held = ExitStack()

    def acquire(self) -> None:
        with ExitStack() as acquired:
            for lock in [self.local, *self.devices]:
                lock.acquire()
                acquired.callback(lock.release)
            self._held = acquired.pop_all()

    def release(self) -> None:
        self._held.close()
