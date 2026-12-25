import numpy as np
import pytest

from perception.association import iou, iou_cost_matrix, pairwise_iou
from perception.detection import Detection


def car(*box):
    return Detection(box, 0.9, 2, "car")


@pytest.mark.parametrize("other, expected", [
    (car(0, 0, 2, 2), 1),
    (car(1, 1, 3, 3), 1 / 7),
    (car(0.5, 0.5, 1.5, 1.5), 0.25),
    (car(2, 0, 3, 2), 0),
    (car(3, 3, 4, 4), 0),
])
def test_overlap(other, expected):
    box = car(0, 0, 2, 2)
    assert iou(box, other) == pytest.approx(expected)
    assert iou(other, box) == pytest.approx(expected)


def test_rectangular_matrix_and_costs():
    previous = [car(0, 0, 2, 2), car(2, 0, 4, 2)]
    current = [previous[1], car(1, 0, 3, 2), previous[0]]
    expected = np.array([[0, 1/3, 1], [1, 1/3, 0]])
    np.testing.assert_allclose(pairwise_iou(previous, current), expected)
    np.testing.assert_allclose(pairwise_iou(current, previous), expected.T)
    np.testing.assert_allclose(iou_cost_matrix(previous, current), 1 - expected)


@pytest.mark.parametrize("rows, columns", [(0, 0), (0, 3), (2, 0)])
def test_empty_frames(rows, columns):
    boxes = [car(0, 0, 1, 1)]
    for function in (pairwise_iou, iou_cost_matrix):
        assert function(boxes * rows, boxes * columns).shape == (rows, columns)
