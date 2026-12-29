"""Deterministic offline execution with named matches or real screenshot frames."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from ..defaults import DEFAULT_REFERENCE
from ..devices.coordinates import CoordinateMapper
from ..devices.protocol import DeviceFrame
from ..exceptions import CancelledError, OcrError
from ..vision.image import crop_frame
from ..vision.ocr import OcrEngine, OcrResult
from .game import Game
from .vision import Box, Frame, Match, Target

Observation = Mapping[Target, tuple[int, int]] | DeviceFrame | Path


class ReplayContext:
    def __init__(
        self, root: Path, frames: Iterable[Observation], ocr: Iterable[list[OcrResult]] | None,
        reference: tuple[int, int], engine_factory: Callable[[], OcrEngine] | None,
    ) -> None:
        self.reference = reference
        self.engine_factory = engine_factory
        self.template_root = root
        self.frames = iter(frames)
        self.ocr_results = iter(ocr) if ocr is not None else None
        self.engine: OcrEngine | None = None
        self._recognized: dict[Box | None, list[OcrResult]] = {}
        self.mapper = CoordinateMapper(*reference, *reference)
        self.current: Observation | None = None
        self.last_frame: DeviceFrame | None = None
        self.signals_dir: Path | None = None
        self.group_id = ""
        self._shared_data: dict[str, bytes] = {}
        self.cancelled = False
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []
        self.keys: list[str] = []
        self.logs: list[dict[str, Any]] = []
        self.captures = 0
        self.time = 0.0

    def advance(self, duration: float) -> None:
        self.time += duration

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise CancelledError("replay cancelled")

    def observe(self) -> Observation:
        self.captures += 1
        current = next(self.frames, self.current)
        if current is None:
            raise ValueError("replay requires at least one frame")
        if isinstance(current, Path):
            import cv2
            import numpy as np

            pixels = cv2.imdecode(np.frombuffer(current.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if pixels is None:
                raise ValueError(f"cannot decode {current}")
            current = DeviceFrame(pixels.shape[1], pixels.shape[0], pixels)
        if isinstance(current, DeviceFrame):
            if self.last_frame and (current.width, current.height) != (self.last_frame.width, self.last_frame.height):
                raise ValueError("replay resolution changed")
            self.mapper = CoordinateMapper(*self.reference, current.width, current.height)
            self.last_frame = current
        if current is not self.current:
            self._recognized.clear()
        self.current = current
        return current

    def capture(self) -> DeviceFrame:
        if not isinstance(self.current, DeviceFrame):
            raise ValueError("pixel access requires screenshot frames")
        return self.current

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def swipe(self, x: int, y: int, end_x: int, end_y: int, *, duration_ms: int) -> None:
        self.swipes.append((x, y, end_x, end_y, duration_ms))
        self.advance(duration_ms / 1000)

    def key(self, keycode: str) -> None:
        self.keys.append(keycode)

    def ocr(self, *, roi: Box | None = None) -> list[OcrResult]:
        if self.ocr_results is None:
            self.observe()
        return self.ocr_current(roi=roi)

    def ocr_current(self, *, roi: Box | None = None) -> list[OcrResult]:
        if self.ocr_results is not None:
            return next(self.ocr_results, [])
        if not isinstance(self.current, DeviceFrame):
            raise OcrError("文字回放需要截图，或通过 Replay(ocr=...) 提供模拟识别结果")
        area = self.mapper.rect(roi).as_tuple() if roi is not None else None
        if area not in self._recognized:
            image = crop_frame(self.current, area)
            try:
                if self.engine is None:
                    if self.engine_factory is None:
                        raise OcrError("请提供 engine_factory 或通过 ocr 参数传入模拟结果")
                    self.engine = self.engine_factory()
                results = self.engine.recognize(image)
            except Exception as exc:
                raise OcrError(f"截图回放 OCR 失败，请检查本地识别环境和模型：{exc}") from exc
            self._recognized[area] = (
                [item.translated(area[0], area[1]) for item in results] if area is not None else list(results)
            )
        return self._recognized[area]

    def log(self, message: str, **fields: Any) -> None:
        self.logs.append({"message": message, **fields})


class Replay(Game):
    """One sample per capture. Hold the last sample until timeout. No real device I/O."""

    def __init__(
        self,
        frames: Iterable[Observation],
        *,
        root: Path | None = None,
        ocr: Iterable[list[OcrResult]] | None = None,
        timeout: float = 300,
        index: int = 0,
        count: int = 1,
        reference: tuple[int, int] = DEFAULT_REFERENCE,
        engine_factory: Callable[[], OcrEngine] | None = None,
    ) -> None:
        self.device = ReplayContext((root or Path.cwd()).resolve(), frames, ocr, reference, engine_factory)
        self.steps: list[dict[str, Any]] = []
        self._last_observation: Frame | None = None
        self._last_sample: Observation | None = None
        self.taps = self.device.taps
        self.swipes = self.device.swipes
        self.keys = self.device.keys
        self.saved: dict[str, Observation] = {}
        super().__init__(
            self.device, clock=lambda: self.device.time, sleeper=self.device.advance, on_step=self.steps.append, timeout=timeout, index=index, count=count
        )

    @property
    def elapsed(self) -> float:
        return self.device.time

    def cancel(self) -> None:
        self.device.cancelled = True

    def close(self) -> None:
        if self.device.engine is not None:
            self.device.engine.close()
            self.device.engine = None

    def save_frame(self, name: str) -> Path:
        self.check()
        current = self.device.current
        self.saved[name] = current if current is not None else self.device.observe()
        return Path(name)

    def _capture(self) -> Frame:
        current = self.device.observe()
        if current is self._last_sample and self._last_observation is not None:
            if self.device.ocr_results is not None:
                self._last_observation._ocr_cache.clear()
            return self._last_observation
        if isinstance(current, Mapping):
            snapshot = dict(current)

            def lookup(target: Target) -> Match | None:
                point = snapshot.get(target)
                return Match(target, point[0], point[1], 1.0) if point is not None else None

            def recognize(roi: Box | None) -> list[OcrResult]:
                self.check()
                return list(self.device.ocr_current(roi=roi))

            self._last_observation = Frame(lookup, recognize=recognize)
        else:
            self._last_observation = super()._capture()
        self._last_sample = current
        return self._last_observation
