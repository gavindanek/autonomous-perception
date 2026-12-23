import argparse
from pathlib import Path
from time import perf_counter

import cv2

FRAMES = Path("data/2011_09_26/2011_09_26_drive_0001_sync/image_02/data")


def play_sequence(directory: Path, detect: bool = False, snapshot: bool = False,
                  device: str = "cpu") -> None:
    image_paths = sorted(directory.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG frames found in {directory}")

    model = None
    if detect or snapshot:
        from ultralytics import YOLO

        Path("models").mkdir(exist_ok=True)
        model = YOLO("models/yolo11n.pt")

    if not snapshot:
        print(f"Found {len(image_paths)} frames. Press Q to quit.")
    try:
        for path in image_paths:
            start = perf_counter()
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"Skipping unreadable frame: {path}")
                continue

            if model is not None:
                # Ultralytics accepts OpenCV's BGR arrays and returns one result per image.
                result = model.predict(frame, conf=0.25, device=device, verbose=False)[0]
                frame = result.plot()
                if snapshot:
                    output = Path("outputs") / f"{path.stem}_yolo.jpg"
                    output.parent.mkdir(exist_ok=True)
                    if not cv2.imwrite(str(output), frame):
                        raise OSError(f"Could not write {output}")
                    print(result.verbose())
                    print(f"Saved {output}")
                    return

            cv2.imshow("KITTI Driving Scene", frame)
            elapsed_ms = (perf_counter() - start) * 1000
            delay = max(1, round(100 - elapsed_ms))
            if cv2.waitKey(delay) in (ord("q"), ord("Q")):
                break
        if snapshot:
            raise ValueError("No readable frames found")
    finally:
        if not snapshot:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View KITTI frames with optional YOLO detection.")
    parser.add_argument("--detect", action="store_true", help="Annotate playback with YOLO")
    parser.add_argument("--snapshot", action="store_true", help="Save the first readable frame with detections and exit")
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu or mps")
    args = parser.parse_args()
    play_sequence(FRAMES, args.detect, args.snapshot, args.device)
