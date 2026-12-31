from dataclasses import dataclass

from .association import match_detections
from .detection import Detection


@dataclass
class _Track:
    detection: Detection
    missed: int = 0


class IoUTracker:
    """Maintain sequence-local IDs using each object's last observed box."""

    def __init__(self, min_iou: float = 0.3, max_missed: int = 2) -> None:
        if not 0 < min_iou <= 1:
            raise ValueError("min_iou must be in (0, 1]")
        if max_missed < 0:
            raise ValueError("max_missed must be nonnegative")
        self.min_iou = min_iou
        self.max_missed = max_missed
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[int]:
        """Call once per frame, even if empty. Return IDs in detection order."""
        active = list(self._tracks)
        previous = [self._tracks[key].detection for key in active]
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
            self._tracks[track_id] = _Track(detection)
            ids.append(track_id)
        return ids
