"""Cooperative rendezvous for workers belonging to a single script launch."""

from __future__ import annotations

import math
import queue
import time
import uuid

from ..exceptions import ScriptTimeoutError
from .game import Game


def sync(game: Game, name: str, timeout: float = 30) -> None:
    """Wait for every instance to reach this point in the same order. A solo run passes immediately."""
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
        raise ValueError('同步点名称应为 1 到 40 个字符')
    if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not math.isfinite(timeout) or not 1 <= timeout <= 300:
        raise ValueError('同步超时应为 1 到 300 秒')
    game.check()
    if game.count == 1:
        return
    channels = getattr(game.context, 'barrier_queues', None)
    if not channels:
        raise RuntimeError('多实例同步需要在同一次多开任务中运行')
    requests, responses = channels
    deadline = time.monotonic() + timeout
    request_id = uuid.uuid4().hex
    name = name.strip()
    event = {'type': 'script_sync', 'run_id': game.context.run_id, 'id': request_id,
             'name': name, 'deadline': deadline}
    requests.put(event)
    try:
        while True:
            game.check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ScriptTimeoutError(f'同步点「{name}」等待超时（{timeout} 秒）')
            try:
                response = responses.get(timeout=min(remaining, 0.05))
            except queue.Empty:
                continue
            # The per-worker response channel can contain late replies from cancelled jobs.
            if response.get('id') != request_id:
                continue
            game.check()
            if error := response.get('error'):
                raise RuntimeError(error)
            return
    except BaseException:
        requests.put({**event, 'abort': True})
        raise
