"""Metric depth from KITTI's rectified color pair."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Calibration:
    size: tuple[int, int]  # width, height in pixels
    focal_px: float
    baseline_m: float

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        fields = {}
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"P_rect_02", "P_rect_03", "S_rect_02", "S_rect_03"}:
                fields[key] = np.array(value.split(), dtype=float)
        if len(fields) != 4 or not all(np.isfinite(v).all() for v in fields.values()):
            raise ValueError("Expected finite KITTI P_rect and S_rect entries for cameras 02 and 03")
        size = fields["S_rect_02"]
        if (size.shape != (2,) or not np.array_equal(size, fields["S_rect_03"])
                or np.any(size <= 0) or np.any(size % 1)):
            raise ValueError("Expected matching positive integer rectified image sizes")
        left = fields["P_rect_02"].reshape(3, 4)
        right = fields["P_rect_03"].reshape(3, 4)
        intrinsic = left[:, :3]
        if (not np.allclose(intrinsic, right[:, :3]) or intrinsic[0, 0] <= 0
                or intrinsic[1, 1] <= 0 or not np.allclose(intrinsic[2], [0, 0, 1])
                or not np.allclose([intrinsic[0, 1], intrinsic[1, 0]], 0)):
            raise ValueError("Expected shared rectified camera intrinsics")
        # Camera center C = -K^-1 p4 for P = [K | p4] in rectified coordinates.
        offset = np.linalg.solve(intrinsic, left[:, 3] - right[:, 3])
        if offset[0] <= 0 or np.any(np.abs(offset[1:]) > 0.01 * offset[0]):
            raise ValueError("Expected a positive horizontal stereo baseline")
        return cls((int(size[0]), int(size[1])), float(left[0, 0]), float(offset[0]))

    def depth(self, disparity: np.ndarray) -> np.ndarray:
        """Left optical-axis Z in meters. Invalid disparities become NaN."""
        result = np.full(disparity.shape, np.nan, dtype=np.float32)
        valid = np.isfinite(disparity) & (disparity > 0)
        np.divide(self.focal_px * self.baseline_m, disparity, out=result, where=valid)
        return result


class StereoDepth:
    def __init__(self, calibration: Calibration) -> None:
        self.calibration = calibration
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=128, blockSize=5,
            P1=8 * 5**2, P2=32 * 5**2, disp12MaxDiff=1,
            uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
        )

    def compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return H x W float32 depth for a synchronized pair of BGR frames."""
        width, height = self.calibration.size
        if left.shape != (height, width, 3) or right.shape != left.shape or width <= 128:
            raise ValueError("Expected matching calibrated BGR frames wider than 128 pixels")
        raw = self.matcher.compute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
                                   cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))
        # OpenCV stores disparities as signed integers with four fractional bits.
        return self.calibration.depth(raw.astype(np.float32) / 16)


def box_depth(depth: np.ndarray, bbox: tuple[float, float, float, float]) -> float | None:
    """Median of the central half of the box, requiring half the patch valid."""
    left, top, right, bottom = bbox
    dx, dy = (right - left) / 4, (bottom - top) / 4
    height, width = depth.shape
    x1, x2 = max(0, round(left + dx)), min(width, round(right - dx))
    y1, y2 = max(0, round(top + dy)), min(height, round(bottom - dy))
    if x2 <= x1 or y2 <= y1:
        return None
    patch = depth[y1:y2, x1:x2]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(valid)) if valid.size * 2 >= patch.size else None
