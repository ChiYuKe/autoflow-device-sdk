from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class OcrResult:
    text: str
    confidence: float
    box: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]

    @property
    def x(self) -> int:
        return min(point[0] for point in self.box)

    @property
    def y(self) -> int:
        return min(point[1] for point in self.box)

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "confidence": round(self.confidence, 6), "box": [list(point) for point in self.box]}

    def translated(self, dx: int, dy: int) -> "OcrResult":
        return OcrResult(
            self.text,
            self.confidence,
            tuple((x + dx, y + dy) for x, y in self.box),  # type: ignore[arg-type]
        )


class OcrEngine(Protocol):
    def recognize(self, image: object) -> list[OcrResult]: ...

    def close(self) -> None: ...
