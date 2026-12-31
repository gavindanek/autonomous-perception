import cv2
import numpy as np
import pytest

from perception.stereo import Calibration, StereoDepth, box_depth


PAIR = """S_rect_02: 320 80
S_rect_03: 320 80
P_rect_02: 100 0 160 10 0 100 40 0 0 0 1 0
P_rect_03: 100 0 160 -40 0 100 40 0 0 0 1 0
"""


def test_metric_depth_and_missing_values(tmp_path):
    path = tmp_path / "calib.txt"
    path.write_text(PAIR)
    calib = Calibration.load(path)
    assert calib.baseline_m == pytest.approx(0.5)
    depth = calib.depth(np.array([5, 10, 0, -1, np.nan, np.inf]))
    np.testing.assert_allclose(depth[:2], [10, 5])
    assert np.isnan(depth[2:]).all()


@pytest.mark.parametrize("bad", ["", PAIR.replace("-40", "20"),
                                 PAIR.replace("-40", "nan"), PAIR.replace("320", "300", 1)])
def test_bad_calibration(tmp_path, bad):
    path = tmp_path / "calib.txt"
    path.write_text(bad)
    with pytest.raises(ValueError):
        Calibration.load(path)


def test_known_shift_recovers_metric_depth():
    gray = np.random.default_rng(42).integers(0, 256, (80, 320), dtype=np.uint8)
    left = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    right = np.zeros_like(left)
    right[:, :-10] = left[:, 10:]
    stereo = StereoDepth(Calibration((320, 80), 100, 0.5))
    depth = stereo.compute(left, right)
    assert depth.shape == gray.shape
    assert box_depth(depth, (150, 10, 300, 70)) == pytest.approx(5, abs=0.1)
    assert box_depth(depth, (0, 0, 80, 70)) is None
    with pytest.raises(ValueError):
        stereo.compute(left, right[:, :-1])


def test_sparse_or_offscreen_boxes():
    depth = np.full((8, 8), np.nan)
    depth[2, 2] = 10
    assert box_depth(depth, (0, 0, 8, 8)) is None
    assert box_depth(depth, (-12, 0, -2, 8)) is None


def test_snapshot_pairs_by_filename_and_fails_on_missing_right(tmp_path, monkeypatch):
    import main
    from perception.detection import Detection

    monkeypatch.chdir(tmp_path)
    (tmp_path / "calib_cam_to_cam.txt").write_text(PAIR)
    left = tmp_path / "drive/image_02/data"
    right = tmp_path / "drive/image_03/data"
    left.mkdir(parents=True)
    right.mkdir(parents=True)
    image = np.zeros((80, 320, 3), dtype=np.uint8)
    cv2.imwrite(str(left / "001.png"), image)
    cv2.imwrite(str(right / "002.png"), image)
    monkeypatch.setattr(main.YoloDetector, "__init__", lambda *args: None)
    monkeypatch.setattr(main.YoloDetector, "detect", lambda *_: [
        Detection((150, 10, 300, 70), 0.9, 2, "car")
    ])
    with pytest.raises(ValueError, match="image_03/data/001.png"):
        main.play_sequence(left, snapshot=True, depth=True)
    cv2.imwrite(str(right / "001.png"), image)
    main.play_sequence(left, snapshot=True, depth=True, kalman=True)
    assert (tmp_path / "outputs/001_depth.jpg").is_file()
