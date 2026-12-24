from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Detection:
    """One observation in original image pixels, measured from the top left."""

    bbox: tuple[float, float, float, float]  # left, top, right, bottom
    confidence: float
    class_id: int
    class_name: str

    def __post_init__(self) -> None:
        if not all(map(isfinite, self.bbox)) or self.width <= 0 or self.height <= 0:
            raise ValueError("Box coordinates must be finite with positive width and height")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.bbox
        return (left + right) / 2, (top + bottom) / 2
