import pytest

from perception.kalman_filter import CenterKalmanFilter


def test_predicts_both_axes_through_missing_observations():
    motion = CenterKalmanFilter((10, 20))
    assert motion.predict() == pytest.approx((10, 20))
    motion.correct((14, 18))
    assert motion.predict() == pytest.approx((18, 16), abs=0.6)
    assert motion.predict() == pytest.approx((22, 14), abs=0.8)


def test_new_observations_reverse_velocity():
    motion = CenterKalmanFilter((0, 0))
    for x in (3, 6, 9, 6, 3, 0, -3):
        motion.predict()
        motion.correct((x, 0))
    assert motion.predict() == pytest.approx((-6, 0), abs=1)
