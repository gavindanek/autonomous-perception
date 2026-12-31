import numpy as np
import pytest

from perception.detection import Detection
from perception.evaluation import CarMetrics, DepthErrors


def test_lidar_collision_and_missing_depth():
    errors = DepthErrors()
    errors.add(np.array([[6., np.nan]]), np.array([[0, 0, 5], [0, 0, 8], [1, 0, 7]]))
    assert errors.report() == dict(lidar_pixels=2, valid_pixels=1, mae_m=1, rmse_m=1)


def test_perfect_detection_fragmented_tracking():
    car = Detection((0, 0, 5, 5), .9, 2, "car")
    metrics = CarMetrics()
    metrics.add({0: car}, {8: car})
    assert metrics.report()["car_hota"] == 1
    metrics.add({0: car}, {9: car})
    report = metrics.report()
    assert report["car_map"] == 1
    assert report["id_switches"] == 1
    assert report["car_hota"] == pytest.approx(.5**.5)
    metrics.add({0: car}, {})
    assert metrics.report()["car_map"] < 1


def test_empty_predictions():
    metrics = CarMetrics()
    metrics.add({0: Detection((0, 0, 5, 5), .9, 2, "car")}, {})
    assert metrics.report()["car_map"] == metrics.report()["car_hota"] == 0
