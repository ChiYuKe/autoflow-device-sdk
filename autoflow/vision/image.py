"""Frame conversion helpers used by OpenCV and OCR."""

from __future__ import annotations

from typing import Any

from ..devices.protocol import frame_from_backend
from ..exceptions import VisionError


def frame_to_bgr(frame: object) -> Any:
    """把后端帧转换成可见方向的 BGR ndarray。"""

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise VisionError("OpenCV and numpy are required for visual recognition") from exc
    value = frame_from_backend(frame)
    if value.format == "png":
        if not isinstance(value.pixels, (bytes, bytearray, memoryview)):
            raise VisionError("PNG frame payload is not a byte buffer")
        encoded = np.frombuffer(value.pixels, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise VisionError("unable to decode PNG frame")
        return image
    if isinstance(value.pixels, np.ndarray):
        array = value.pixels
        if array.ndim == 3 and array.shape[2] == 4:
            conversion = cv2.COLOR_RGBA2BGR if value.format == "rgba" else cv2.COLOR_BGRA2BGR
            image = cv2.cvtColor(array, conversion)
        elif array.ndim == 3 and array.shape[2] == 3:
            image = array
        else:
            raise VisionError(f"unsupported pixel array shape: {array.shape}")
    else:
        if not isinstance(value.pixels, (bytes, bytearray, memoryview)):
            raise VisionError("frame pixels are not a byte buffer")
        try:
            array = np.frombuffer(value.pixels, dtype=np.uint8)
        except (TypeError, ValueError) as exc:
            raise VisionError("frame pixels are not a byte buffer") from exc
        expected = value.width * value.height * 4
        if array.size != expected:
            raise VisionError(f"raw {value.format} buffer has {array.size} bytes, expected {expected}")
        conversion = cv2.COLOR_RGBA2BGR if value.format == "rgba" else cv2.COLOR_BGRA2BGR
        image = cv2.cvtColor(array.reshape(value.height, value.width, 4), conversion)
        image = np.flipud(image)
    return image


def crop_frame(frame: object, roi: tuple[int, int, int, int] | None = None) -> Any:
    """按 ROI 裁剪帧；ROI 越界时抛出 VisionError。"""

    image = frame_to_bgr(frame)
    if roi is None:
        return image
    x, y, width, height = roi
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > image.shape[1] or y + height > image.shape[0]:
        raise VisionError(f"ROI is outside frame: {roi}")
    return image[y : y + height, x : x + width]


__all__ = ["crop_frame", "frame_to_bgr"]
