"""Short histories of measured box centers, never predicted observations."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Motion:
    position: np.ndarray
    relative: np.ndarray | None = None
    compensated: np.ndarray | None = None

    def forecast(self, seconds: float) -> np.ndarray | None:
        """Constant world velocity expressed in the current camera frame."""
        if self.compensated is None:
            return None
        return self.position + self.compensated * seconds


class MotionEstimator:
    def __init__(self):
        self.history = {}
        self.last_time = -np.inf

    def update(self, time: float, pose: np.ndarray,
               positions: dict[int, np.ndarray]) -> dict[int, Motion]:
        if not np.isfinite(time) or time <= self.last_time:
            raise ValueError("Expected increasing timestamps in seconds")
        self.last_time = time
        rotation = pose[:3, :3]
        result = {}
        for key, point in positions.items():
            world = rotation @ point + pose[:3, 3]
            samples = self.history.setdefault(key, [])
            if samples and time - samples[-1][0] > 0.35:
                samples.clear()
            samples.append((time, point, world))
            samples[:] = [s for s in samples if time - s[0] <= 0.6]
            motion = result[key] = Motion(point)
            if len(samples) < 3:
                continue
            # Median pairwise slope limits the effect of isolated stereo outliers.
            i, j = np.triu_indices(len(samples), 1)
            times = np.array([s[0] for s in samples])
            values = np.array([np.concatenate(s[1:]) for s in samples])
            slopes = (values[j] - values[i]) / (times[j] - times[i])[:, None]
            velocity = np.median(slopes, axis=0)
            motion.relative = velocity[:3]
            motion.compensated = rotation.T @ velocity[3:]
        self.history = {k: v for k, v in self.history.items() if time - v[-1][0] <= 0.35}
        return result
