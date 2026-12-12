import numpy as np

from pedhog.detector import DetectorConfig, HOGPedestrianDetector
from pedhog.evaluate import detection_curve
from pedhog.hog import hog_feature_map


def make_detector(weights, bias=0.0):
    return HOGPedestrianDetector(weights, bias, config=DetectorConfig(pad_fraction=0.0))


def test_score_map_matches_explicit_window_scoring():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (200, 160), dtype=np.uint8)
    w = rng.normal(size=3780).astype(np.float32)
    det = make_detector(w, bias=0.5)
    windows, scores = det.score_windows(image, threshold=-np.inf)
    # first window at scale 1 is the top-left 64x128 crop
    first = np.nonzero((windows[:, 0] == 0) & (windows[:, 1] == 0) & (windows[:, 2] == 64))[0][0]
    # the shifted-sum shortcut must equal a plain dot product with the flattened window descriptor
    expected = hog_feature_map(image)[:15, :7].ravel() @ w + 0.5
    assert np.isclose(scores[first], expected, rtol=1e-4, atol=1e-4)


def test_save_load_round_trip(tmp_path):
    det = make_detector(np.arange(3780, dtype=np.float32), bias=-1.25)
    det.person_aspect = 0.37
    path = tmp_path / "model.npz"
    det.save(path)
    loaded = HOGPedestrianDetector.load(path)
    assert np.array_equal(loaded.weights, det.weights)
    assert loaded.bias == -1.25 and loaded.person_aspect == 0.37
    assert loaded.config == det.config


def test_detect_on_blank_image_returns_nothing():
    det = make_detector(np.zeros(3780, np.float32), bias=-1.0)
    boxes, scores = det.detect(np.zeros((240, 320, 3), np.uint8))
    assert boxes.shape == (0, 4) and scores.shape == (0,)


def test_detection_curve_perfect_predictions():
    gt = [np.array([[0, 0, 10, 20]], np.float32), np.array([[5, 5, 15, 25]], np.float32)]
    preds = [(g.copy(), np.array([1.0])) for g in gt]
    curve = detection_curve(preds, gt)
    assert curve.average_precision == 1.0
    assert curve.recall[-1] == 1.0
