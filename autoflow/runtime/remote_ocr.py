"""Synchronous, cancellable worker proxy for shared OCR."""

from __future__ import annotations

import queue
import uuid
from typing import Any

from ..exceptions import CancelledError, OcrError


class RemoteOcrEngine:
    """Proxy used by an instance process to the supervisor's shared OCR pool."""

    def __init__(self, request_queue: Any, response_queue: Any, instance_id: str, *, cancel_event: Any | None = None) -> None:
        self.request_queue = request_queue
        self.response_queue = response_queue
        self.instance_id = instance_id
        self.cancel_event = cancel_event

    def recognize(self, image: object) -> list[Any]:
        self._check_cancelled()
        request_id = uuid.uuid4().hex
        self.request_queue.put({"type": "ocr_request", "id": request_id, "instance_id": self.instance_id, "image": image})
        while True:
            self._check_cancelled()
            try:
                response = self.response_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if response.get("id") != request_id:
                continue
            if response.get("error"):
                raise OcrError(str(response["error"]))
            return response.get("results", [])

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CancelledError("task cancellation requested during OCR")

    def close(self) -> None:
        return None
