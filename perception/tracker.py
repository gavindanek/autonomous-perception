from dataclasses import dataclass, replace

from .association import match_detections
from .detection import Detection
from .kalman_filter import CenterKalmanFilter


@dataclass
class _Track:
    detection: Detection
    motion: CenterKalmanFilter | None
    missed: int = 0

    def predict(self) -> Detection:
        if self.motion is None:
            return self.detection
        x, y = self.motion.predict()
        w, h = self.detection.width / 2, self.detection.height / 2
        return replace(self.detection, bbox=(x - w, y - h, x + w, y + h))

    def observe(self, detection: Detection) -> None:
        if self.motion is not None:
            self.motion.correct(detection.center)
        self.detection = detection
        self.missed = 0


class IoUTracker:
    """Maintain sequence-local IDs using observed or predicted boxes."""

    def __init__(self, min_iou: float = 0.3, max_missed: int = 2,
                 *, kalman: bool = False) -> None:
        if not 0 < min_iou <= 1:
            raise ValueError("min_iou must be in (0, 1]")
        if max_missed < 0:
            raise ValueError("max_missed must be nonnegative")
        self.kalman = kalman
        self.min_iou = min_iou
        self.max_missed = max_missed
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[int]:
        """Call once per frame, even if empty. Return IDs in detection order."""
        active = list(self._tracks)
        previous = [self._tracks[key].predict() for key in active]
        matches = match_detections(previous, detections, self.min_iou)
        assigned = {j: active[i] for i, j in matches}

        for key in set(active) - set(assigned.values()):
            track = self._tracks[key]
            track.missed += 1
            if track.missed > self.max_missed:
                del self._tracks[key]

        ids = []
        for j, detection in enumerate(detections):
            track_id = assigned.get(j)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                motion = CenterKalmanFilter(detection.center) if self.kalman else None
                self._tracks[track_id] = _Track(detection, motion)
            else:
                self._tracks[track_id].observe(detection)
            ids.append(track_id)
        return ids
