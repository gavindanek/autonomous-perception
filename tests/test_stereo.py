import cv2
import numpy as np
import pytest

from perception.stereo import Calibration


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
