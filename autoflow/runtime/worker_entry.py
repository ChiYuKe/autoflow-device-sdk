"""Spawn-safe entry point. Construct all device and logging state in the child."""

from __future__ import annotations

from typing import Any

from ..config.model import AppConfig, InstanceConfig
from .remote_ocr import RemoteOcrEngine
from .runner import TaskRunner
from .worker import serve_worker


def worker_main(
    config: AppConfig,
    instance: InstanceConfig,
    command_queue: Any,
    control_queue: Any,
    event_queue: Any,
    response_queue: Any,
    *,
    runner_factory: type[TaskRunner] = TaskRunner,
) -> None:
    """Pass an importable runner class, never a live runner with open resources."""
    runner = runner_factory(config)
    serve_worker(
        runner.execute, instance, command_queue, control_queue, event_queue, response_queue,
        ocr_factory=RemoteOcrEngine,
    )