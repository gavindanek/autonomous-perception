"""Development metrics on projected KITTI raw cars and sparse LiDAR."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .association import pairwise_iou
from .detection import Detection
from .geometry import Camera


def car_labels(path: Path, camera: Camera, size: tuple[int, int]) -> dict:
    labels = defaultdict(dict)
    for key, item in enumerate(ET.parse(path).findall("tracklets/item")):
        if item.findtext("objectType") != "Car":
            continue
        dimensions = [float(item.findtext(name)) for name in ("l", "w", "h")]
        corners = np.array(list(product([-.5, .5], [-.5, .5], [0, 1]))) * dimensions
        for frame, pose in enumerate(item.findall("poses/item"), int(item.findtext("first_frame"))):
            if int(pose.findtext("truncation")) not in (0, 1):
                continue
            translation = [float(pose.findtext(name)) for name in ("tx", "ty", "tz")]
            rotation = Rotation.from_euler("z", float(pose.findtext("rz")))
            pixels = camera.project(rotation.apply(corners) + translation)
            if len(pixels) != 8:
                continue
            uv = pixels[:, :2].clip(0, size)
            low, high = uv.min(axis=0), uv.max(axis=0)
            if np.all(high > low):
                labels[frame][key] = Detection((*low, *high), 1., 2, "car")
    return labels


class DepthErrors:
    def __init__(self):
        self.total = self.valid = 0
        self.absolute = self.squared = 0.

    def add(self, depth: np.ndarray, projected: np.ndarray) -> None:
        h, w = depth.shape
        u, v = np.rint(projected[:, :2]).astype(int).T
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        # At collisions the closest return is the visible surface.
        truth = np.full(depth.shape, np.inf)
        np.minimum.at(truth, (v[inside], u[inside]), projected[inside, 2])
        mask = (truth >= 3) & (truth <= 80)
        self.total += int(mask.sum())
        mask &= np.isfinite(depth) & (depth > 0)
        error = depth[mask] - truth[mask]
        self.valid += len(error)
        self.absolute += float(np.abs(error).sum())
        self.squared += float(np.square(error).sum())

    def report(self):
        return dict(lidar_pixels=self.total, valid_pixels=self.valid,
                    mae_m=self.absolute/self.valid if self.valid else None,
                    rmse_m=(self.squared/self.valid)**.5 if self.valid else None)


class CarMetrics:
    """Single-class AP and tracking metrics. Store overlaps, never images."""

    def __init__(self):
        self.frames = []
        self.gt = Counter()
        self.pred = Counter()
        self.potential = Counter()

    def add(self, labels: dict, predictions: dict) -> None:
        predictions = dict(sorted(predictions.items(), key=lambda pair: -pair[1].confidence))
        ids, tracks = list(labels), list(predictions)
        self.gt.update(ids)
        self.pred.update(tracks)
        scores = [d.confidence for d in predictions.values()]
        iou = pairwise_iou(list(labels.values()), list(predictions.values()))
        self.frames.append((ids, tracks, scores, iou))
        # HOTA's global alignment discounts ambiguous frame-level correspondences.
        denominator = iou.sum(0) + iou.sum(1)[:, None] - iou
        for i, j in zip(*np.nonzero(iou)):
            self.potential[ids[i], tracks[j]] += iou[i, j] / denominator[i, j]

    def _ap(self, threshold):
        ranked = []
        for _, _, scores, matrix in self.frames:
            available = matrix.copy()
            for j, score in enumerate(scores):
                hit = False
                if len(available):
                    i = available[:, j].argmax()
                    if available[i, j] >= threshold:
                        hit = True
                        available[i] = 0
                ranked.append((score, hit))
        ranked.sort(key=lambda pair: -pair[0])
        tp = np.cumsum([hit for _, hit in ranked])
        precision = tp / np.arange(1, len(tp)+1)
        recall = tp / self.gt.total()
        return np.mean([precision[recall >= r].max(initial=0.) for r in np.linspace(0, 1, 101)])

    def report(self):
        if not self.gt:
            raise ValueError("No projected car labels in evaluation frames")
        alignment = {pair: value / (self.gt[pair[0]] + self.pred[pair[1]] - value)
                     for pair, value in self.potential.items()}
        counts = [Counter() for _ in range(19)]
        previous = {}
        switches = 0
        for ids, tracks, _, iou in self.frames:
            if not iou.size:
                continue
            weights = np.array([[alignment.get((a, b), 0) for b in tracks] for a in ids])
            rows, cols = linear_sum_assignment(weights * iou, maximize=True)
            for i, j in zip(rows, cols):
                for n, counter in enumerate(counts, 1):
                    if iou[i, j] >= n/20:
                        counter[ids[i], tracks[j]] += 1
            # Separate IoU assignment for ID switches at 0.5.
            rows, cols = linear_sum_assignment(np.where(iou >= .5, iou, 0), maximize=True)
            for i, j in zip(rows, cols):
                if iou[i, j] >= .5:
                    switches += int(previous.get(ids[i], tracks[j]) != tracks[j])
                    previous[ids[i]] = tracks[j]
        hota = []
        for counter in counts:
            association = sum(n*n / (self.gt[a] + self.pred[b] - n)
                              for (a, b), n in counter.items())
            hota.append((association / (self.gt.total()+self.pred.total()-counter.total()))**.5)
        ap = [self._ap(n/20) for n in range(10, 20)]
        return dict(car_labels=self.gt.total(), car_predictions=self.pred.total(),
                    car_ap50=float(ap[0]), car_map=float(np.mean(ap)),
                    car_hota=float(np.mean(hota)), id_switches=switches)
