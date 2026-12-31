import cv2
import numpy as np

from .detection import Detection


def draw_detections(frame: np.ndarray, detections: list[Detection],
                    track_ids: list[int] | None = None,
                    depths: list[float | None] | None = None) -> np.ndarray:
    # Keep the original pixels available for later processing.
    image = frame.copy()
    height, width = image.shape[:2]
    color = (80, 230, 160)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for index, detection in enumerate(detections):
        # Round only when drawing. Tracking will use the full precision.
        x1, y1, x2, y2 = map(round, detection.bbox)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        if track_ids is not None:
            label = f"#{track_ids[index]} {label}"
        if depths is not None:
            z = depths[index]
            label += f" {z:.1f} m" if z is not None else " N/A"
        (w, h), baseline = cv2.getTextSize(label, font, 0.5, 1)
        # Keep labels visible near the top and right edges.
        x = max(0, min(x1, width - w - 6))
        y = max(h + 4, min(y1 - baseline - 3, height - baseline - 2))
        cv2.rectangle(image, (x, y - h - 4), (x + w + 6, y + baseline + 1), color, -1)
        cv2.putText(image, label, (x + 3, y), font, 0.5, (15, 25, 20), 1, cv2.LINE_AA)
    return image
