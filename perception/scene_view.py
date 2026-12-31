"""Ground-connected road candidate mask and a metric top-down view."""

import cv2
import numpy as np

from .motion import Motion


def road_mask(frame: np.ndarray, depth: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Near-level KITTI road baseline with approximate camera height 1.65 m."""
    h, w = depth.shape
    rows = np.arange(h, dtype=np.float32)[:, None]
    y = depth * ((rows - float(k[1, 2])) / float(k[1, 1]))
    ground = ((depth > 3) & (depth < 45) & (np.abs(y - 1.65) < .25 + .012 * depth))
    # Rail beds and grass may be level with the road but have dense edges.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0))
    ground &= cv2.blur(edges, (15, 15)) < 45
    joined = cv2.morphologyEx(ground.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((7, 7), np.uint8))
    _, labels = cv2.connectedComponents(joined)
    seed = labels[3*h//4:9*h//10, 2*w//5:3*w//5]
    counts = np.bincount(seed.ravel())
    if len(counts) < 2:
        return np.zeros_like(ground)
    return ground & (labels == 1 + np.argmax(counts[1:]))


def overlay_road(frame: np.ndarray, mask: np.ndarray) -> None:
    tint = np.full_like(frame, (130, 160, 40))
    cv2.copyTo(cv2.addWeighted(frame, .65, tint, .35, 0), mask.astype(np.uint8), frame)


def overhead(height: int, tracks: dict[int, Motion]) -> np.ndarray:
    """Fixed current camera axes. One-second world-motion arrows."""
    panel = np.full((height, 320, 3), (32, 26, 22), np.uint8)
    scale = (height - 60) / 60

    def pixel(x, z):
        return round(160 + scale*x), round(height - 24 - scale*z)

    def text(label, at, color=(190, 190, 190)):
        cv2.putText(panel, label, at, cv2.FONT_HERSHEY_SIMPLEX, .44, color, 1, cv2.LINE_AA)

    for z in range(0, 61, 10):
        row = pixel(0, z)[1]
        cv2.line(panel, (0, row), (319, row), (65, 59, 53))
        text(f"{z}m", (4, row - 3))
    for x in range(-20, 21, 10):
        cv2.line(panel, pixel(x, 0), pixel(x, 60), (65, 59, 53))
    text("XZ  /  1 s forecast  /  relative Vz", (44, 18))
    cv2.drawMarker(panel, pixel(0, 0), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
    for key, motion in tracks.items():
        x, _, z = motion.position
        start = pixel(x, z)
        if not (0 < z <= 60 and 0 <= start[0] < 320):
            continue
        end = motion.forecast(1.)
        label = f"#{key}"
        if end is not None:
            cv2.arrowedLine(panel, start, pixel(end[0], end[2]), (50, 190, 255), 2)
            label += f" {motion.relative[2]:+.1f}m/s"
        cv2.circle(panel, start, 4, (80, 230, 160), -1)
        text(label, (min(start[0]+5, 200), start[1]-4))
    return panel
