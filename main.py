from pathlib import Path

import cv2


def play_sequence(directory: Path) -> None:
    image_paths = sorted(directory.glob("*.png"))
    if not image_paths:
        print(f"No PNG frames found in {directory}")
        return

    print(f"Found {len(image_paths)} frames. Press Q to quit.")
    try:
        for path in image_paths:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"Skipping unreadable frame: {path}")
                continue

            cv2.imshow("KITTI Driving Scene", frame)
            if cv2.waitKey(100) in (ord("q"), ord("Q")):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    play_sequence(Path("data/2011_09_26/2011_09_26_drive_0001_sync/image_02/data"))
