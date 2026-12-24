from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def load_frames(directory: Path) -> Iterator[tuple[Path, np.ndarray]]:
    # KITTI pads frame numbers with zeros, so filenames sort in time order.
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG frames found in {directory}")

    # Decode one frame at a time to keep memory use low.
    readable = False
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Skipping unreadable frame: {path}")
            continue
        readable = True
        yield path, frame
    if not readable:
        raise ValueError(f"No readable frames in {directory}")
