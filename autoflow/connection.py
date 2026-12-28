"""Exclusive access to a configured device, independent of script scheduling."""

from collections.abc import Iterator
from contextlib import contextmanager

from .config.model import AppConfig
from .devices.factory import connect_at_task_boundary
from .devices.protocol import DeviceBackend
from .exceptions import ConfigError
from .project import normalize_project_config
from .runtime.device_guard import DeviceGuard


@contextmanager
def connect_device(config: AppConfig, instance_id: str) -> Iterator[DeviceBackend]:
    """Hold the runtime locks until the connected backend has been closed."""
    config = normalize_project_config(config)
    try:
        instance = config.instance(instance_id)
    except StopIteration as exc:
        raise ConfigError(f'unknown instance: {instance_id}') from exc
    if not instance.enabled:
        raise ConfigError(f'disabled instance: {instance_id}')
    guard = DeviceGuard(config.artifact_dir / 'locks', instance)
    guard.acquire()
    try:
        retry = config.retry
        backend, _ = connect_at_task_boundary(
            config, instance, attempts=retry.connection_attempts,
            base_delay_seconds=retry.base_delay_seconds, max_delay_seconds=retry.max_delay_seconds,
        )
        try:
            yield backend
        finally:
            backend.close()
    finally:
        guard.release()
