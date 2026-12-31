"""Constant-velocity image motion, one time step per processed frame."""

import cv2
import numpy as np


class CenterKalmanFilter:
    """Estimate [cx, cy, vx, vy] in pixels and pixels/frame from box centers."""

    def __init__(self, center: tuple[float, float]) -> None:
        kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        kf.statePost = np.array([*center, 0, 0], dtype=float).reshape(4, 1)
        kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)
        kf.measurementMatrix = np.eye(2, 4)
        # Starting guesses: 2 px center noise, 10 px/frame velocity uncertainty.
        kf.measurementNoiseCov = 4 * np.eye(2)
        kf.errorCovPost = np.diag([4., 4., 100., 100.])
        # Independent acceleration per axis, standard deviation 2 px/frame².
        acceleration = np.vstack((0.5 * np.eye(2), np.eye(2)))
        kf.processNoiseCov = 4 * acceleration @ acceleration.T
        self._filter = kf

    def predict(self) -> tuple[float, float]:
        """Advance once, including on frames without a measurement."""
        state = self._filter.predict()
        return float(state[0, 0]), float(state[1, 0])

    def correct(self, center: tuple[float, float]) -> None:
        """Update the prediction with a matched detector observation."""
        self._filter.correct(np.asarray(center, dtype=float).reshape(2, 1))
