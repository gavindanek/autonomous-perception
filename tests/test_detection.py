from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from perception.detection import Detection
from perception.detector import YoloDetector
from perception.frame_loader import load_frames
from perception.visualization import draw_detections


def test_geometry():
    car = Detection((0.5, 2, 5, 6), 0.8, 2, "car")
    assert (car.width, car.height, car.area) == (4.5, 4, 18)
    assert car.center == (2.75, 4)


@pytest.mark.parametrize("box", [(0, 0, 0, 2), (0, 3, 2, 1), (0, 0, float("inf"), 2)])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        Detection(box, 0.8, 2, "car")


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan")])
def test_invalid_score(score):
    with pytest.raises(ValueError):
        Detection((0, 0, 1, 1), score, 2, "car")


def test_loader(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(load_frames(tmp_path))
    (tmp_path / "02.png").touch()
    with pytest.raises(ValueError):
        list(load_frames(tmp_path))
    for number in (3, 1):
        cv2.imwrite(str(tmp_path / f"{number:02}.png"), np.zeros((10, 10, 3), np.uint8))
    assert [p.name for p, _ in load_frames(tmp_path)] == ["01.png", "03.png"]


def test_predictions_and_drawing(monkeypatch):
    # Fake the model so this test needs no weights or GPU.
    import sys
    library = Mock()
    monkeypatch.setitem(sys.modules, "ultralytics", library)
    detector = YoloDetector("cpu", 0.6)
    result = Mock()
    result.names = {2: "car"}
    detector.model.predict.return_value = [result]
    rows = result.boxes.data.detach.return_value.cpu.return_value.tolist
    rows.return_value = [[1.5, 2, 40, 45, 0.9, 2], [0, 0, 0, 1, 0.8, 2]]
    frame = np.zeros((60, 120, 3), np.uint8)
    cars = detector.detect(frame)
    detector.model.predict.assert_called_once_with(frame, conf=0.6, device="cpu", verbose=False)
    assert cars == [Detection((1.5, 2, 40, 45), 0.9, 2, "car")]
    assert draw_detections(frame, cars).any()
    assert not frame.any()
    rows.return_value = []
    assert detector.detect(frame) == []
