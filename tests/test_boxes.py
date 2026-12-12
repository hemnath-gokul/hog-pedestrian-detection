import numpy as np

from pedhog.boxes import iou, non_max_suppression
from pedhog.dataset import person_box_to_window, window_to_person_box


def test_iou_identical_and_disjoint():
    a = np.array([0, 0, 10, 10], np.float32)
    assert iou(a, a[None])[0] == 1.0
    assert iou(a, np.array([[20, 20, 30, 30]]))[0] == 0.0


def test_iou_half_overlap():
    a = np.array([0, 0, 10, 10], np.float32)
    assert np.isclose(iou(a, np.array([[5, 0, 15, 10]]))[0], 50 / 150)


def test_nms_keeps_best_of_overlapping_and_distinct_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.5, 0.9, 0.3])
    assert list(non_max_suppression(boxes, scores, 0.3)) == [1, 2]


def test_window_conversion_round_trip():
    box = np.array([100, 50, 140, 150], np.float32)   # 40 x 100 person
    window = person_box_to_window(box)
    assert np.isclose((window[3] - window[1]) / (window[2] - window[0]), 2.0)
    back = window_to_person_box(window, aspect=0.4)[0]
    assert np.allclose(back, box, atol=1e-3)
