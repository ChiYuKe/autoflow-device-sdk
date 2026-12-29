"""Synchronous per-device script API. One Game and one template cache per run."""

from __future__ import annotations

import math
import os
import random
import sys
import traceback
import time
from collections.abc import Mapping, Sequence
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

    @property
    def group_id(self) -> str:
        """当前多开任务分组标识，单开或未分组时为空字符串。"""
        value = getattr(self.context, "group_id", "")
        return value if isinstance(value, str) else ""

    def load(self, catalog: str) -> None:
        """按名称加载画面模板库，加载后可直接用目标名称查找或点击。"""
        self._vision.load(catalog)

    def on_screen(self, target: Target, handler: Callable[[Match], None], *, priority: int = 0, limit: int = 3) -> Callable[[], None]:
        """注册画面处理函数。识别到目标时调用 handler，传入匹配结果。priority 设置优先级，limit 限制连续处理次数。返回可取消注册的函数。"""
        if limit < 1:
            raise ValueError("limit must be positive")
        rule = _Interrupt(target, handler, priority, limit)
        self._handlers.append(rule)
        self._handlers.sort(key=lambda r: r.priority, reverse=True)

        def remove() -> None:
            self._handlers[:] = [item for item in self._handlers if item is not rule]

        return remove

    def log(self, message: str, **fields: Any) -> None:
        """写入运行日志。message 为消息内容，可用额外的关键字参数记录相关数据。"""
        self.context.log(message, **fields)

    def save_frame(self, name: str) -> Path:
        """保存最近一次观察到的画面并返回文件路径。尚未观察过画面时才会截图。"""
        self.check()
        frame = self.context.last_frame
        return Path(self.context.save_frame(self.context.capture() if frame is None else frame, name))

    def check(self) -> None:
        """检查任务是否已取消或超时。长循环中应定期调用，方便及时停止任务。"""
        self.context.check_cancelled()
        if self._clock() >= self._deadline:
            path = " → ".join(name for _, name in self._steps) or "脚本"
            raise ScriptTimeoutError(f"{path} 超时")

    def sleep(self, seconds: float) -> None:
        """等待指定秒数。等待期间持续检查任务是否已取消或超时。"""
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
        """用 with game.step("步骤名") 记录执行步骤。timeout 为超时秒数，嵌套步骤也受外层时限约束。"""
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
        """获取当前画面。在同一帧上检查已注册的弹窗，处理后重新截图。可用返回的 Frame 多次查找目标。"""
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

    def wait(self, *targets: Target, timeout: float = 10, interval: float = 0.2, stable: int = 1) -> Match:
        """按传入顺序查找目标，返回首个匹配结果。timeout 为超时秒数，interval 为检查间隔秒数，stable 为连续命中帧数。超时抛出 ScreenTimeout。"""
        if interval <= 0 or not math.isfinite(interval) or timeout < 0 or not math.isfinite(timeout):
            raise ValueError("invalid polling interval or wait timeout")
        if type(stable) is not int or stable < 1:
            raise ValueError("stable 必须是大于等于 1 的整数")
        if not targets:
            raise ValueError("wait requires at least one target")
        end = self._clock() + timeout
        last_target: Target | None = None
        streak = 0
        while True:
            hit = self.frame().first(*targets)
            if hit is not None:
                streak = streak + 1 if hit.target == last_target else 1
                last_target = hit.target
                if streak >= stable:
                    return hit
            else:
                last_target = None
                streak = 0
            left = end - self._clock()
            if left <= 0:
                raise ScreenTimeout(f"等待画面超时 {targets}")
            self.sleep(min(left, interval))

    def navigate(self, destination: str, screens: Mapping[str, Sequence[Target]],
                 buttons: Mapping[str, Target], *, timeout: float = 15) -> Frame:
        """自动前往目标画面，返回确认到达的帧。screens 为各画面必须同时出现的特征，buttons 为从各画面前往目标的下一步按钮。

        连续两帧确认画面后才操作。每个来源画面最多点击一次，未知或冲突时等待，超时抛出 ScreenTimeout。
        """
        if destination not in screens or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("目标画面未定义或导航超时参数无效")
        deadline = self._clock() + timeout
        visited: set[str] = set()
        previous = None
        reason = "未识别到唯一画面"
        while self._clock() < deadline:
            frame = self.frame()
            current = frame.identify(screens)
            if current is not None and current == previous:
                if current == destination:
                    self.log(f"已到达{destination}")
                    return frame
                if current not in buttons:
                    raise ScreenTimeout(f"没有从{current}前往{destination}的路线")
                if current not in visited:
                    hit = frame.find(buttons[current])
                    reason = f"{current}未找到入口"
                    if hit:
                        self.log(f"当前画面为{current}，点击入口前往{destination}")
                        self.tap(hit.x, hit.y, random_offset=3)
                        visited.add(current)
                        reason = f"点击{current}入口后未确认到达"
            previous = current
            self.sleep(0.3)
        raise ScreenTimeout(f"前往{destination}超时，{reason}")

    def visible(self, target: Target) -> bool:
        """获取新画面并检查目标是否可见，找到时返回 True，否则返回 False。"""
        return self.frame().find(target) is not None

    def tap(
        self,
        x: int,
        y: int,
        *,
        random_offset: int | tuple[int, int] = DEFAULT_CLICK_OFFSET,
        random_interval: tuple[float, float] = DEFAULT_CLICK_INTERVAL,
    ) -> None:
        """按参考坐标点击；random_offset 支持单个整数或 (dx, dy) 两轴独立偏移，random_interval 指定点击前等待秒数范围。"""
        self.check()
        if type(random_offset) is int:
            dx = dy = random_offset
        elif (
            isinstance(random_offset, tuple)
            and len(random_offset) == 2
            and all(type(v) is int for v in random_offset)
        ):
            dx, dy = random_offset
        else:
            raise ValueError("随机偏移应为 0 到 1920 的整数像素或 (dx, dy) 整数二元组")
        if not (0 <= dx <= 1920 and 0 <= dy <= 1920):
            raise ValueError("随机偏移应为 0 到 1920 的整数像素")
        if (
            not isinstance(random_interval, (tuple, list))
            or len(random_interval) != 2
            or not all(type(t) in (int, float) for t in random_interval)
            or not 0 <= random_interval[0] <= random_interval[1] <= 60
        ):
            raise ValueError("随机等待应满足 0 ≤ 最短 ≤ 最长 ≤ 60 秒")
        if dx or dy:
            mapper = self.context.mapper
            if not (0 <= x < mapper.reference_width and 0 <= y < mapper.reference_height):
                raise ValueError("点击位置超出参考画面")
            x = random.randint(max(0, x - dx), min(mapper.reference_width - 1, x + dx))
            y = random.randint(max(0, y - dy), min(mapper.reference_height - 1, y + dy))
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

    def key(self, keycode: str) -> None:
        """发送设备按键事件（例如 BACK、HOME）。"""
        if not isinstance(keycode, str) or not keycode.strip():
            raise ValueError("按键名称不能为空")
        self.check()
        self.context.key(keycode.strip())
        self.check()

    def click_text(
        self,
        text: str,
        *,
        timeout: float = 10,
        random_offset: int | tuple[int, int] = DEFAULT_CLICK_OFFSET,
        random_interval: tuple[float, float] = DEFAULT_CLICK_INTERVAL,
    ) -> bool:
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

    def click(
        self,
        target: Target,
        *,
        timeout: float = 5,
        until: Target | None = None,
        attempts: int = 2,
        optional: bool = False,
        page: bool = False,
        offset: tuple[int, int] = (0, 0),
        random_offset: int | tuple[int, int] = DEFAULT_CLICK_OFFSET,
        random_interval: tuple[float, float] = DEFAULT_CLICK_INTERVAL,
    ) -> bool:
        """定位并点击目标，每次点击前重新定位。支持用 offset=(dx, dy) 相对命中中心偏移点击。目标消失后不再重试。until 指定点击后等待的目标，attempts 限制点击次数。optional 为 True 时，未找到目标则返回 False。page 为 True 时点击后短暂等待，不能同时指定 until。"""
        if attempts < 1 or (page and until is not None):
            raise ValueError("use positive attempts and either page or until")
        if not (isinstance(offset, tuple) and len(offset) == 2 and all(type(v) is int for v in offset)):
            raise ValueError("offset 必须是 (dx, dy) 整数二元组")
        ox, oy = offset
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
            self.tap(hit.x + ox, hit.y + oy, random_offset=random_offset, random_interval=random_interval)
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

    def _shared_key(self, key: str) -> str:
        if not isinstance(key, str) or not key or "/" in key or "\\" in key or ".." in key or key in {".", ".."}:
            raise ValueError(f"无效的共享数据键名：{key}")
        return f"{self.group_id}-{key}" if self.group_id else key

    def shared_file(self, key: str) -> Path:
        """返回同组共享数据对应的信号文件路径，按本次任务分组隔离。"""
        signals_dir = getattr(self.context, "signals_dir", None)
        if signals_dir is None:
            raise RuntimeError("当前运行环境未配置 signals_dir，无法获取共享文件路径")
        return Path(signals_dir) / self._shared_key(key)

    def share(self, key: str, data: bytes) -> None:
        """向同组实例原子写入共享字节数据，供其他实例通过 read_shared 读取。"""
        self.check()
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("共享数据必须是 bytes")
        raw = bytes(data)
        signals_dir = getattr(self.context, "signals_dir", None)
        if signals_dir is None:
            store = getattr(self.context, "_shared_data", None)
            if isinstance(store, dict):
                store[self._shared_key(key)] = raw
                return
            raise RuntimeError("当前运行环境未配置 signals_dir，无法写入共享数据")
        path = self.shared_file(key)
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temp.write_bytes(raw)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def read_shared(self, key: str, *, timeout: float = 0, interval: float = 0.25) -> bytes | None:
        """读取同组实例共享的字节数据；未就绪时在 timeout 秒内轮询等待，超时返回 None。"""
        if interval <= 0 or not math.isfinite(interval) or timeout < 0 or not math.isfinite(timeout):
            raise ValueError("invalid polling interval or read_shared timeout")
        end = self._clock() + timeout
        signals_dir = getattr(self.context, "signals_dir", None)
        while True:
            self.check()
            if signals_dir is None:
                store = getattr(self.context, "_shared_data", None)
                if isinstance(store, dict):
                    if (value := store.get(self._shared_key(key))) is not None:
                        return value
                else:
                    raise RuntimeError("当前运行环境未配置 signals_dir，无法读取共享数据")
            else:
                path = self.shared_file(key)
                if path.is_file():
                    return path.read_bytes()
            left = end - self._clock()
            if left <= 0:
                return None
            self.sleep(min(left, interval))

    def clear_shared(self, key: str) -> None:
        """清理当前任务分组下指定键名的共享数据。"""
        signals_dir = getattr(self.context, "signals_dir", None)
        if signals_dir is None:
            store = getattr(self.context, "_shared_data", None)
            if isinstance(store, dict):
                store.pop(self._shared_key(key), None)
            return
        self.shared_file(key).unlink(missing_ok=True)

    def text(self, name: str, roi: Box, timeout: float = 0) -> tuple[int, int] | None:
        """在 roi 区域内识别文字。仅有一处与 name 完全匹配时返回中心坐标，否则在等待结束后返回 None。timeout 为 0 时只识别一次。"""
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
