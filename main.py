import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2

from perception.detector import YoloDetector
from perception.frame_loader import load_frames
from perception.stereo import Calibration, StereoDepth, box_depth
from perception.tracker import IoUTracker
from perception.visualization import draw_detections

FRAMES = Path("data/2011_09_26/2011_09_26_drive_0001_sync/image_02/data")


def play_sequence(directory: Path, detect: bool = False, snapshot: bool = False,
                  device: str = "cpu", confidence: float = 0.25, track: bool = False,
                  kalman: bool = False, depth: bool = False) -> None:
    drive = directory.parent.parent
    stereo = None
    if depth:
        stereo = StereoDepth(Calibration.load(drive.parent / "calib_cam_to_cam.txt"))
        detect = True
    # Reuse one model for the whole drive.
    track = track or kalman
    detector = YoloDetector(device, confidence) if detect or snapshot or track else None
    tracker = IoUTracker(kalman=kalman) if track else None
    if not snapshot:
        print("Press Q to quit.")
    try:
        start = perf_counter()
        for path, frame in load_frames(directory):
            if detector is not None:
                detections = detector.detect(frame)
                ids = tracker.update(detections) if tracker is not None else None
                depths = None
                if stereo is not None:
                    right_path = drive / "image_03" / "data" / path.name
                    right = cv2.imread(str(right_path))
                    if right is None:
                        raise ValueError(f"Missing or unreadable right frame: {right_path}")
                    depth_map = stereo.compute(frame, right)
                    depths = [box_depth(depth_map, d.bbox) for d in detections]
                frame = draw_detections(frame, detections, ids, depths)

                # Save the first readable frame and stop.
                if snapshot:
                    suffix = "depth" if depth else "yolo"
                    output = Path("outputs") / f"{path.stem}_{suffix}.jpg"
                    output.parent.mkdir(exist_ok=True)
                    if not cv2.imwrite(str(output), frame):
                        raise OSError(f"Could not write {output}")
                    counts = Counter(d.class_name for d in detections)
                    print(f"Saved {output} with {len(detections)} detections: {dict(counts)}")
                    return

            cv2.imshow("KITTI Driving Scene", frame)
            # At 10 FPS, each frame gets 100 ms, including processing time.
            elapsed_ms = (perf_counter() - start) * 1000
            # Wait at least 1 ms because zero would pause playback.
            delay = max(1, round(100 - elapsed_ms))
            if cv2.waitKey(delay) in (ord("q"), ord("Q")):
                break
            start = perf_counter()
    finally:
        # Close the window even if playback fails.
        if not snapshot:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    # Read playback options when running this file directly.
    parser = argparse.ArgumentParser(description="View KITTI frames with optional YOLO detection.")
    parser.add_argument("--depth", action="store_true", help="Show stereo depth in meters")
    parser.add_argument("--kalman", action="store_true", help="Track using predicted box centers")
    parser.add_argument("--track", action="store_true", help="Detect and display persistent IDs")
    parser.add_argument("--detect", action="store_true", help="Annotate playback with YOLO")
    parser.add_argument("--snapshot", action="store_true", help="Save the first annotated frame and exit")
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu or mps")
    parser.add_argument("--confidence", type=float, default=0.25, help="Detection threshold (0 to 1)")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    play_sequence(FRAMES, args.detect, args.snapshot, args.device, args.confidence, args.track,
                  args.kalman, args.depth)
