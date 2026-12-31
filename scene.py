"""Offline KITTI scene export and optional development evaluation."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np

from main import FRAMES
from perception.detector import YoloDetector
from perception.evaluation import CarMetrics, DepthErrors, car_labels
from perception.frame_loader import load_frames
from perception.geometry import Camera, Poses
from perception.motion import MotionEstimator
from perception.scene_view import overhead, overlay_road, road_mask
from perception.stereo import Calibration, StereoDepth, box_depth
from perception.tracker import IoUTracker
from perception.visualization import draw_detections


def peak_memory_mib():
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def run(args):
    drive = args.drive
    camera = Camera(drive.parent)
    poses = Poses(drive, camera)
    calibration = Calibration.load(drive.parent / "calib_cam_to_cam.txt")
    stereo = StereoDepth(calibration)
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    detector = YoloDetector(args.device, args.confidence, weights=args.weights, size=args.size)
    tracker = IoUTracker(kalman=True)
    motion = MotionEstimator()
    if args.evaluate:
        labels = car_labels(drive / "tracklet_labels.xml", camera, calibration.size)
        baseline = IoUTracker()
        metrics = {"kalman": CarMetrics(), "iou": CarMetrics()}
        errors = DepthErrors()

    args.output.mkdir(parents=True, exist_ok=False)
    width, height = calibration.size
    fps = 1 / np.median(np.diff(poses.seconds)) if len(poses.seconds) > 1 else 10.
    output = args.output / "scene.mp4"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width + 320 + width % 2, height + height % 2))
    if not writer.isOpened():
        raise OSError(f"Cannot open video writer for {output}")
    elapsed = []
    start = perf_counter()
    try:
        with (args.output / "tracks.jsonl").open("w") as stream:
            for path, frame in load_frames(drive / "image_02/data"):
                tick = perf_counter()
                index = int(path.stem)
                timestamp, pose = poses.at(index)
                right = cv2.imread(str(drive / "image_03/data" / path.name))
                if right is None:
                    raise ValueError(f"Missing right frame {path.name}")
                depth = stereo.compute(frame, right)
                detections = detector.detect(frame)
                ids = tracker.update(detections)
                distances = [box_depth(depth, d.bbox) for d in detections]
                points = {key: camera.position(d.center, z)
                          for key, d, z in zip(ids, detections, distances) if z is not None}
                tracks = motion.update(timestamp, pose, points)
                mask = road_mask(frame, depth, camera.k)
                overlay_road(frame, mask)
                image = draw_detections(frame, detections, ids, distances)
                view = np.hstack((image, overhead(height, tracks)))
                elapsed.append(perf_counter() - tick)
                writer.write(cv2.copyMakeBorder(view, 0, height % 2, 0, width % 2,
                                                cv2.BORDER_CONSTANT))
                records = []
                for key, detection in zip(ids, detections):
                    record = dict(id=key, label=detection.class_name, bbox=detection.bbox,
                                  confidence=detection.confidence, xyz_m=None,
                                  relative_mps=None, compensated_mps=None, forecast_1s_m=None)
                    if key in tracks:
                        state = tracks[key]
                        record["xyz_m"] = state.position.tolist()
                        if state.relative is not None:
                            record.update(relative_mps=state.relative.tolist(),
                                          compensated_mps=state.compensated.tolist(),
                                          forecast_1s_m=state.forecast(1).tolist())
                    records.append(record)
                stream.write(json.dumps(dict(frame=index, seconds=timestamp, objects=records,
                                             road_pixels=int(mask.sum())), allow_nan=False) + "\n")
                if args.evaluate:
                    for name, keys in (("kalman", ids), ("iou", baseline.update(detections))):
                        cars = {i: d for i, d in zip(keys, detections) if d.class_name == "car"}
                        metrics[name].add(labels[index], cars)
                    scan = drive / "velodyne_points/data" / f"{path.stem}.bin"
                    lidar = np.fromfile(scan, "<f4").reshape(-1, 4)
                    errors.add(depth, camera.project(lidar[:, :3]))
    finally:
        writer.release()
    duration = perf_counter() - start
    report = dict(config=vars(args), platform=platform.platform(), cpu=platform.machine(),
                  opencv=cv2.__version__, frames=len(elapsed), export_fps=len(elapsed)/duration,
                  median_processing_ms=float(np.median(elapsed)*1000),
                  p95_processing_ms=float(np.percentile(elapsed, 95)*1000))
    if args.evaluate:
        report.update(depth=errors.report(), cars={k: v.report() for k, v in metrics.items()})
    report["peak_rss_mib"] = peak_memory_mib()
    summary = json.dumps(report, default=str, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, default=FRAMES.parents[1])
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate", action="store_true", help="Read tracklets and LiDAR")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 32:
        parser.error("Use a positive detector size divisible by 32")
    run(args)
