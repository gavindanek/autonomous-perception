import numpy as np
import pytest

from perception.motion import MotionEstimator


def test_irregular_samples_and_moving_camera():
    estimator = MotionEstimator()
    pose = np.eye(4)
    for t in (0, .12, .21):
        pose[2, 3] = 10 * t
        point = np.array([2 * t, 0, 20 - 10 * t])
        track = estimator.update(t, pose, {1: point})[1]
    np.testing.assert_allclose(track.relative, [2, 0, -10])
    np.testing.assert_allclose(track.compensated, [2, 0, 0], atol=1e-9)
    np.testing.assert_allclose(track.forecast(1), point + [2, 0, 0])
    assert estimator.update(1., pose, {1: point})[1].forecast(1) is None
    with pytest.raises(ValueError):
        estimator.update(1., pose, {})


def test_rotation_keeps_stationary_world_object_fixed():
    estimator = MotionEstimator()
    for t in (0, .1, .2):
        pose = np.eye(4)
        c, s = np.cos(t), np.sin(t)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        point = pose[:3, :3].T @ [0, 0, 20]
        track = estimator.update(t, pose, {3: point})[3]
    np.testing.assert_allclose(track.compensated, 0, atol=1e-9)
