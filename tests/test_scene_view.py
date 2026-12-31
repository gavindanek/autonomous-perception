import numpy as np

from perception.scene_view import road_mask, overhead, overlay_road
from perception.motion import Motion


def test_road_excludes_obstacles_and_missing_depth():
    k = np.array([[100, 0, 80], [0, 100, 40], [0, 0, 1]])
    depth = np.full((100, 160), np.nan)
    depth[50:90] = 165 / np.arange(10, 50)[:, None]
    depth[65:76, 50:60] = 12
    frame = np.zeros((100, 160, 3), np.uint8)
    frame[:, 110:150:4] = 255
    mask = road_mask(frame, depth, k)
    assert not mask[75, 130]
    assert mask[80, 80] and not mask[70, 55] and not mask[0].any()
    image = np.zeros((100, 160, 3), np.uint8)
    overlay_road(image, mask)
    assert image[80, 80].any() and not image[70, 55].any()
    assert not road_mask(frame, depth * np.nan, k).any()


def test_forecast_draws_on_metric_grid():
    motion = Motion(np.array([0, 0, 20]), np.zeros(3), np.array([5, 0, 0]))
    image = overhead(360, {1: motion})
    assert image.shape == (360, 320, 3)
    assert image[236, 180, 2] == 255
