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


def test_projection_uses_camera_offset_and_clips_cuboids(tmp_path):
    from perception.geometry import Camera
    from perception.evaluation import car_labels

    identity = "1 0 0 0 1 0 0 0 1"
    for name in ("imu_to_velo", "velo_to_cam"):
        (tmp_path / f"calib_{name}.txt").write_text(f"R: {identity}\nT: 0 0 0\n")
    (tmp_path / "calib_cam_to_cam.txt").write_text(
        f"R_rect_00: {identity}\nP_rect_02: 100 0 50 10 0 100 40 0 0 0 1 0")
    camera = Camera(tmp_path)
    projected = camera.project(np.array([[0, 0, 10], [0, 0, -10]]))
    np.testing.assert_allclose(projected, [[51, 40, 10]])
    point = camera.position((51, 40), 10)
    np.testing.assert_allclose(camera.to_imu @ [*point, 1], [0, 0, 10, 1], atol=1e-9)
    path = tmp_path / "tracklets.xml"
    path.write_text("""<root><tracklets><item><objectType>Car</objectType>
        <h>2</h><w>2</w><l>4</l><first_frame>7</first_frame>
        <poses><item><tx>4</tx><ty>0</ty><tz>10</tz><rz>0</rz>
        <truncation>1</truncation></item></poses></item></tracklets></root>""")
    cars = car_labels(path, camera, (100, 80))
    np.testing.assert_allclose(cars[7][0].bbox, [67.5, 30, 100, 50])
