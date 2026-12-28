"""Frame conversion helpers used by OpenCV and OCR."""

from __future__ import annotations

from pathlib import Path

from ..devices.protocol import frame_from_backend
from ..exceptions import VisionError
from .image import frame_to_bgr


def write_frame(path: Path | str, frame: object) -> Path:
    """Persist either the original PNG payload or a BGR image."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    value = frame_from_backend(frame)
    if value.format == "png":
        if not isinstance(value.pixels, (bytes, bytearray, memoryview)):
            raise VisionError("PNG frame payload is not a byte buffer")
        destination.write_bytes(bytes(value.pixels))
        return destination
    if value.format == "bgra" and isinstance(value.pixels, (bytes, bytearray, memoryview)):
        # Preserve the zero-copy native buffer path and avoid OpenCV rejecting
        # the vertically flipped, negative-stride view on Windows.
        from ..devices.mumu import write_bgra_png

        write_bgra_png(destination, value.width, value.height, value.pixels)
        return destination
    try:
        import cv2
    except ImportError:
        from ..devices.mumu import write_bgra_png

        write_bgra_png(destination, value.width, value.height, value.pixels)
        return destination
    # flipud() in frame_to_bgr returns a negative-stride view; make it
    # contiguous before passing it to OpenCV's encoder. Writing the encoded
    # bytes with pathlib keeps non-ASCII Windows paths working reliably.
    extension = destination.suffix.lower() or ".png"
    try:
        encoded, payload = cv2.imencode(extension, frame_to_bgr(value).copy())
    except cv2.error as exc:
        raise VisionError(f"unable to encode frame: {destination}") from exc
    if not encoded:
        raise VisionError(f"unable to encode frame: {destination}")
    try:
        destination.write_bytes(payload.tobytes())
    except OSError as exc:
        raise VisionError(f"unable to write frame: {destination}") from exc
    return destination
