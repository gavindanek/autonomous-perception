import pytest

from perception.detection import Detection
from perception.tracker import IoUTracker


def box(x, label=2):
    return Detection((x, 0, x + 10, 10), 0.9, label, "car" if label == 2 else "bus")


def test_reordering_entries_and_class_changes():
    tracker = IoUTracker()
    assert tracker.update([]) == []
    assert tracker.update([box(0), box(30)]) == [1, 2]
    assert tracker.update([box(31), box(1), box(60)]) == [2, 1, 3]
    assert tracker.update([box(31, 5), box(100)]) == [4, 5]


def test_global_assignment_preserves_two_eligible_matches():
    tracker = IoUTracker()
    tracker.update([box(0), box(5)])
    # Greedily assigning the exact match leaves the second track stranded.
    assert tracker.update([box(0), box(-5)]) == [2, 1]


def test_misses_reset_on_recovery_and_expired_ids_are_never_reused():
    tracker = IoUTracker()
    assert tracker.update([box(0)]) == [1]
    for _ in range(2):
        assert tracker.update([]) == []
        assert tracker.update([]) == []
        assert tracker.update([box(0)]) == [1]
    for _ in range(3):
        tracker.update([])
    assert tracker.update([box(0)]) == [2]


def test_inclusive_threshold_and_one_to_one_matching():
    tracker = IoUTracker(min_iou=1)
    tracker.update([box(0)])
    assert sorted(tracker.update([box(0), box(0)])) == [1, 2]
    assert tracker.update([box(1)]) == [3]


@pytest.mark.parametrize("kwargs", [{"min_iou": 0}, {"min_iou": 1.1}, {"max_missed": -1}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        IoUTracker(**kwargs)


@pytest.mark.parametrize("kalman, expected", [(False, 2), (True, 1)])
def test_motion_bridges_gap_beyond_last_box(kalman, expected):
    tracker = IoUTracker(kalman=kalman)
    for x in (0, 4, 8):
        assert tracker.update([box(x)]) == [1]
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    assert tracker.update([box(20)]) == [expected]


def test_motion_preserves_ids_when_objects_cross():
    tracker = IoUTracker(kalman=True)
    for x in (0, 4, 8, 12, 16):
        assert tracker.update([box(x), box(20 - x)]) == [1, 2]


def test_predictions_expire_and_respect_classes():
    tracker = IoUTracker(kalman=True, max_missed=0)
    assert tracker.update([box(0)]) == [1]
    assert tracker.update([box(0, 5)]) == [2]
    assert tracker.update([]) == []
    assert tracker.update([box(0, 5)]) == [3]
