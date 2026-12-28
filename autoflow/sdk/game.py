"""Synchronous per-device script API. One Game and one template cache per run."""

from __future__ import annotations

import math
import random
import sys
import traceback
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from ..exceptions import CancelledError, ScriptTimeoutError

from .vision import Box, Frame, Match, Target, Vision


# 与工作台 step-model.ts 的 clickDefaults 一致，显式传 0 可关闭对应项。
DEFAULT_CLICK_OFFSET = 8
DEFAULT_CLICK_INTERVAL = (0.2, 0.6)


class ScreenTimeout(TimeoutError):
    """A screen did not appear or a click could not be confirmed."""


class RecoveryError(RuntimeError):
    """An interrupt handler failed to clear a recurring screen."""


@dataclass(frozen=True)
class _Interrupt:
    target: Target
    handler: Callable[[Match], None]
    priority: int
    limit: int


class Game:
    def __init__(
        self,
        context: Any,
        *,
        index: int = 0,
        count: int = 1,
        timeout: float = 21600,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        on_start: Callable[[dict[str, Any]], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0 or not 0 <= index < count:
            raise ValueError("invalid script timeout or instance index")
        self._clock = clock
        self._pause = sleeper
        self.context = context
        self.index, self.count = index, count
        self._vision = Vision(context, self.check)
        self.root = self._vision.root
        self.images = self._vision.images
        self._handlers: list[_Interrupt] = []
        self._handling = False
        self._steps: list[tuple[str, str]] = []
        self._deadline = self._clock() + timeout
        self._on_step, self._on_start = on_step, on_start
        self._step = 0

    def load(self, catalog: str) -> None:
        self._vision.load(catalog)

    def on_screen(self, target: Target, handler: Callable[[Match], None], *, priority: int = 0, limit: int = 3) -> Callable[[], None]:
        """Register a synchronous interrupt. Return a function that unregisters it."""
        if limit < 1:
            raise ValueError("limit must be positive")
        rule = _Interrupt(target, handler, priority, limit)
        self._handlers.append(rule)
        self._handlers.sort(key=lambda r: r.priority, reverse=True)

        def remove() -> None:
            self._handlers[:] = [item for item in self._handlers if item is not rule]

        return remove

    def log(self, message: str, **fields: Any) -> None:
        self.context.log(message, **fields)

    def save_frame(self, name: str) -> Path:
        """Save the last observed frame, capturing only if no frame exists."""
        self.check()
        frame = self.context.last_frame
        return Path(self.context.save_frame(self.context.capture() if frame is None else frame, name))

    def check(self) -> None:
        self.context.check_cancelled()
        if self._clock() >= self._deadline:
            path = " → ".join(name for _, name in self._steps) or "脚本"
            raise ScriptTimeoutError(f"{path} 超时")

    def sleep(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be finite and nonnegative")
        end = self._clock() + seconds
        while True:
            self.check()
            left = end - self._clock()
            if left <= 0:
                return
            self._pause(max(0.0, min(left, 0.05, self._deadline - self._clock())))

    @contextmanager
    def step(self, name: str, timeout: float = 300) -> Iterator[None]:
        self.check()
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("step timeout must be finite and positive")
        previous = self._deadline
        start = self._clock()
        self._deadline = min(previous, start + timeout)
        self._step += 1
        self._steps.append((f"py_{self._step}", name))
        event: dict[str, Any] = dict(
            step_path=[key for key, _ in self._steps],
            step_id=self._steps[-1][0],
            action="python",
            name=name,
            breadcrumb=" → ".join(label for _, label in self._steps),
            attempt=1,
            started_at=time.time(),
        )
        # A contextmanager generator is entered by contextlib on behalf of the caller.
        caller = sys._getframe(2)
        location = Path(caller.f_code.co_filename)
        if location.is_relative_to(self.root / "scripts"):
            event["source"] = {"file": location.relative_to(self.root).as_posix(), "line": caller.f_lineno, "function": caller.f_code.co_name}
        del caller
        try:
            if self._on_start:
                self._on_start(dict(event, status="running"))
            yield
            self.check()
            event["status"] = "succeeded"
        except BaseException as exc:
            for entry in reversed(traceback.extract_tb(exc.__traceback__)):
                location = Path(entry.filename)
                if location.is_relative_to(self.root / "scripts"):
                    event["source"] = {"file": location.relative_to(self.root).as_posix(), "line": entry.lineno, "function": entry.name}
                    event["error_breadcrumb"] = f"{event['breadcrumb']} · {location.name}:{entry.lineno}"
                    break
            event.update(status="cancelled" if isinstance(exc, CancelledError) else "failed", error=str(exc))
            raise
        finally:
            self._steps.pop()
            self._deadline = previous
            if self._on_step:
                self._on_step(dict(event, duration_ms=round((self._clock() - start) * 1000, 2), finished_at=time.time()))

    def _capture(self) -> Frame:
        return self._vision.capture()

    def frame(self) -> Frame:
        """Check interrupts on the same frame, then discard it after any intervention."""
        if not self._handlers or self._handling:
            self.check()
            observation = self._capture()
            self.check()
            return observation
        hits: dict[int, int] = {}
        while True:
            self.check()
            frame = self._capture()
            self.check()
            for rule in self._handlers:
                hit = frame.find(rule.target)
                if hit is None:
                    continue
                count = hits.get(id(rule), 0)
                if count >= rule.limit:
                    raise RecoveryError(f"画面 {rule.target} 处理 {count} 次后仍未恢复")
                hits[id(rule)] = count + 1
                self._handling = True
                try:
                    with self.step(f"处理弹窗 {rule.target}", timeout=15):
                        rule.handler(hit)
                finally:
                    self._handling = False
                self.sleep(0.15)
                break
            else:
                return frame

    def wait(self, *targets: Target, timeout: float = 10, interval: float = 0.2) -> Match:
        if interval <= 0 or not math.isfinite(interval) or timeout < 0 or not math.isfinite(timeout):
            raise ValueError("invalid polling interval or wait timeout")
        if not targets:
            raise ValueError("wait requires at least one target")
        end = self._clock() + timeout
        while True:
            if hit := self.frame().first(*targets):
                return hit
            left = end - self._clock()
            if left <= 0:
                raise ScreenTimeout(f"等待画面超时 {targets}")
            self.sleep(min(left, interval))

    def visible(self, target: Target) -> bool:
        return self.frame().find(target) is not None

    def tap(self, x: int, y: int, *, random_offset: int = DEFAULT_CLICK_OFFSET,
            random_interval: tuple[float, float] = DEFAULT_CLICK_INTERVAL) -> None:
        """按参考坐标点击；可指定各轴最大偏移像素和点击前等待秒数范围。"""
        self.check()
        if type(random_offset) is not int or not 0 <= random_offset <= 1920:
            raise ValueError('随机偏移应为 0 到 1920 的整数像素')
        if (not isinstance(random_interval, (tuple, list)) or len(random_interval) != 2
                or not all(type(t) in (int, float) for t in random_interval)
                or not 0 <= random_interval[0] <= random_interval[1] <= 60):
            raise ValueError('随机等待应满足 0 ≤ 最短 ≤ 最长 ≤ 60 秒')
        if random_offset:
            mapper = self.context.mapper
            if not (0 <= x < mapper.reference_width and 0 <= y < mapper.reference_height):
                raise ValueError('点击位置超出参考画面')
            x = random.randint(max(0, x - random_offset), min(mapper.reference_width - 1, x + random_offset))
            y = random.randint(max(0, y - random_offset), min(mapper.reference_height - 1, y + random_offset))
        if random_interval[1]:
            self.sleep(random.uniform(*random_interval))
        self.context.tap(x, y)

    def swipe(self, x: int, y: int, end_x: int, end_y: int, duration_ms: int = 500) -> None:
        """按参考坐标滑动一次，时长为 100–5000 毫秒。"""
        self.check()
        mapper = self.context.mapper
        if type(duration_ms) is not int or not 100 <= duration_ms <= 5000:
            raise ValueError("滑动时长必须是 100 到 5000 之间的整数毫秒")
        for px, py in ((x, y), (end_x, end_y)):
            if type(px) is not int or type(py) is not int or not (0 <= px < mapper.reference_width and 0 <= py < mapper.reference_height):
                raise ValueError("滑动位置必须是参考画面内的整数坐标")
        # DeviceSession maps each endpoint once, and the backend performs the entire gesture.
        self.context.swipe(x, y, end_x, end_y, duration_ms=duration_ms)
        self.check()

    def click_text(self, text: str, *, timeout: float = 10, random_offset: int = DEFAULT_CLICK_OFFSET,
                   random_interval: tuple[float, float] = DEFAULT_CLICK_INTERVAL) -> bool:
        """全屏查找唯一完整匹配的 OCR 文字，点击一次；超时抛出 ScreenTimeout。"""
        self.check()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("请输入需要点击的文字")
        if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("文字识别超时必须是非负有限秒数")
        mapper = self.context.mapper
        deadline = self._clock() + timeout
        point = self.text(text.strip(), (0, 0, mapper.reference_width, mapper.reference_height), timeout=timeout)
        # A blocking OCR call can finish after the UI timeout. Never act on that stale result.
        if point is None or (timeout > 0 and self._clock() > deadline):
            raise ScreenTimeout(f"未找到唯一匹配的文字「{text.strip()}」")
        self.tap(*point, random_offset=random_offset, random_interval=random_interval)
        return True

    def click(self, target: Target, *, timeout: float = 5, until: Target | None = None, attempts: int = 2,
              optional: bool = False, page: bool = False, random_offset: int = DEFAULT_CLICK_OFFSET,
              random_interval: tuple[float, float] = DEFAULT_CLICK_INTERVAL) -> bool:
        """Re-locate before every tap. Never retry after a confirmed disappearance."""
        if attempts < 1 or (page and until is not None):
            raise ValueError("use positive attempts and either page or until")
        for attempt in range(attempts):
            try:
                hit = self.wait(target, timeout=0 if optional or attempt else timeout)
            except ScreenTimeout:
                if attempt:
                    if until is not None:
                        self.wait(until, timeout=timeout)
                    return True
                if optional:
                    return False
                raise
            self.tap(hit.x, hit.y, random_offset=random_offset, random_interval=random_interval)
            if page:
                self.sleep(0.4)
                return True
            end = self._clock() + 3
            while True:
                frame = self.frame()
                if until is not None and frame.find(until):
                    return True
                if not frame.find(target):
                    if until is not None:
                        self.wait(until, timeout=timeout)
                    return True
                if self._clock() >= end:
                    break
                self.sleep(0.15)
        raise ScreenTimeout(f"点击后画面未变化 {target}")

    def text(self, name: str, roi: Box, timeout: float = 0) -> tuple[int, int] | None:
        """Only a unique exact OCR match can be clicked."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("invalid OCR timeout")
        end = self._clock() + timeout
        while True:
            self.check()
            if self._handlers and not self._handling:
                self.frame()
                results = self.context.ocr_current(roi=roi)
            else:
                results = self.context.ocr(roi=roi)
            self.check()
            matches = [item for item in results if item.text.strip() == name and item.confidence >= 0.8]
            if len(matches) == 1:
                box = matches[0].box
                xs, ys = zip(*box)
                mapper = self.context.mapper
                return round((min(xs) + max(xs)) / (2 * mapper.scale_x)), round((min(ys) + max(ys)) / (2 * mapper.scale_y))
            left = end - self._clock()
            if left <= 0:
                return None
            self.sleep(min(0.3, left))
