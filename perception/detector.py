from pathlib import Path

import numpy as np

from .detection import Detection


class YoloDetector:
    def __init__(self, device: str = "cpu", confidence: float = 0.25, *,
                 weights: Path = Path("models/yolo11n.pt"), size: int | None = None) -> None:
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

        # Plain playback never needs to import YOLO.
        from ultralytics import YOLO

        Path("models").mkdir(exist_ok=True)
        self.model = YOLO(str(weights))
        self.options = {} if size is None else {"imgsz": size}
        self.device = device
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        # OpenCV supplies one BGR image, so we need only the first result.
        result = self.model.predict(
            frame, conf=self.confidence, device=self.device, verbose=False, **self.options
        )[0]

        # Move all boxes to the CPU together. Each row describes one object.
        rows = result.boxes.data.detach().cpu().tolist()
        detections = []
        for left, top, right, bottom, score, label in rows:
            # Clipping a box at the image edge can leave it with no area.
            if right <= left or bottom <= top:
                continue
            class_id = int(label)
            detections.append(Detection(
                bbox=(left, top, right, bottom),
                confidence=score,
                class_id=class_id,
                class_name=result.names[class_id],
            ))
        return detections
