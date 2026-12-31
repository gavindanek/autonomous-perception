"""Compare detections, using original image coordinates."""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from numpy.typing import NDArray

from .detection import Detection


def iou(first: Detection, second: Detection) -> float:
    """Return the fraction of the combined box area shared by both boxes."""
    return float(pairwise_iou([first], [second])[0, 0])


def pairwise_iou(
    previous: Sequence[Detection], current: Sequence[Detection]
) -> NDArray[np.float64]:
    """Return overlaps in [0, 1], with previous rows and current columns."""
    if not previous or not current:
        return np.empty((len(previous), len(current)), dtype=np.float64)

    # Give each previous box a row and each current box a column.
    a = np.array([d.bbox for d in previous], dtype=np.float64)[:, None, :]
    b = np.array([d.bbox for d in current], dtype=np.float64)[None, :, :]

    # The intersection starts at the later corner and ends at the earlier one.
    top_left = np.maximum(a[..., :2], b[..., :2])
    bottom_right = np.minimum(a[..., 2:], b[..., 2:])
    width_height = np.maximum(bottom_right - top_left, 0)
    intersection = width_height[..., 0] * width_height[..., 1]

    # Subtract the shared area once because both boxes include it.
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - intersection
    return intersection / union


def iou_cost_matrix(
    previous: Sequence[Detection], current: Sequence[Detection]
) -> NDArray[np.float64]:
    """Convert overlap to assignment cost. Identical boxes cost 0, disjoint boxes 1."""
    return 1.0 - pairwise_iou(previous, current)


def match_detections(
    previous: Sequence[Detection], current: Sequence[Detection], min_iou: float
) -> list[tuple[int, int]]:
    """Return one-to-one (previous, current) indices for eligible pairs."""
    if not 0 < min_iou <= 1:
        raise ValueError("min_iou must be in (0, 1]")
    if not previous or not current:
        return []

    costs = iou_cost_matrix(previous, current)
    same_class = np.equal.outer(
        [d.class_id for d in previous], [d.class_id for d in current]
    )
    eligible = same_class & (costs <= 1 - min_iou)
    # One invalid pair costs more than all valid pairs combined. This
    # maximizes valid match count before minimizing total overlap cost.
    costs[~eligible] = min(costs.shape) + 1
    rows, cols = linear_sum_assignment(costs)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if eligible[i, j]]
