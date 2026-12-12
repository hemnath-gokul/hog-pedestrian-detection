"""Training: HOG features -> linear SVM, with hard negative mining."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import LinearSVC

from .boxes import iou_matrix
from .dataset import (Sample, crop_window, mean_person_aspect, person_box_to_window,
                      positive_windows, random_negative_windows)
from .detector import DetectorConfig, HOGPedestrianDetector
from .hog import HOGParams, hog_descriptor

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    negatives_per_image: int = 20
    c_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)
    mining_rounds: int = 2
    mining_threshold: float = 0.0       # windows scoring above this are mined
    mining_max_per_image: int = 30
    mining_max_iou: float = 0.3         # a window overlapping a person more than this is not a negative
    seed: int = 42


def features(windows: list[np.ndarray], params: HOGParams) -> np.ndarray:
    return np.stack([hog_descriptor(w, params) for w in windows]).astype(np.float32)


def select_c(X: np.ndarray, y: np.ndarray, grid, seed: int) -> tuple[float, dict]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = {}
    for c in grid:
        svm = LinearSVC(C=c, max_iter=20000)
        results[c] = float(cross_val_score(svm, X, y, cv=cv, scoring="average_precision").mean())
        log.info("  C=%-6g  CV average precision = %.4f", c, results[c])
    best = max(results, key=results.get)
    return best, results


def fit_svm(X: np.ndarray, y: np.ndarray, c: float) -> LinearSVC:
    return LinearSVC(C=c, max_iter=20000).fit(X, y)


def mine_hard_negatives(detector: HOGPedestrianDetector, samples: list[Sample],
                        cfg: TrainConfig) -> list[np.ndarray]:
    """Run the current detector on training images; keep confident false positives."""
    hard = []
    for s in samples:
        img = s.load()
        windows, scores = detector.score_windows(img, threshold=cfg.mining_threshold)
        if len(windows) == 0:
            continue
        gt_windows = np.array([person_box_to_window(b) for b in s.boxes]).reshape(-1, 4)
        if len(gt_windows):
            overlap = iou_matrix(windows, gt_windows).max(axis=1)
            windows, scores = windows[overlap < cfg.mining_max_iou], scores[overlap < cfg.mining_max_iou]
        for idx in np.argsort(-scores)[: cfg.mining_max_per_image]:
            hard.append(crop_window(img, windows[idx]))
    return hard


def train_detector(train_samples: list[Sample], cfg: TrainConfig = TrainConfig(),
                   hog_params: HOGParams = HOGParams()) -> tuple[HOGPedestrianDetector, dict]:
    t0 = time.time()
    pos = positive_windows(train_samples)
    neg = random_negative_windows(train_samples, cfg.negatives_per_image, seed=cfg.seed)
    log.info("Initial set: %d positives (with flips), %d random negatives", len(pos), len(neg))

    X_pos, X_neg = features(pos, hog_params), features(neg, hog_params)
    X = np.concatenate([X_pos, X_neg])
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])

    log.info("Selecting C by 5-fold cross-validation")
    c, cv_scores = select_c(X, y, cfg.c_grid, cfg.seed)
    log.info("Best C = %g", c)

    aspect = mean_person_aspect(train_samples)
    svm = fit_svm(X, y, c)
    detector = HOGPedestrianDetector(svm.coef_.ravel(), float(svm.intercept_[0]),
                                     person_aspect=aspect, hog_params=hog_params,
                                     config=DetectorConfig())
    history = [{"round": 0, "positives": int(len(X_pos)), "negatives": int((y == 0).sum())}]

    for r in range(1, cfg.mining_rounds + 1):
        hard = mine_hard_negatives(detector, train_samples, cfg)
        log.info("Mining round %d: %d hard negatives", r, len(hard))
        history.append({"round": r, "hard_negatives_found": len(hard)})
        if not hard:
            break
        X = np.concatenate([X, features(hard, hog_params)])
        y = np.concatenate([y, np.zeros(len(hard))])
        svm = fit_svm(X, y, c)
        detector = HOGPedestrianDetector(svm.coef_.ravel(), float(svm.intercept_[0]),
                                         person_aspect=aspect, hog_params=hog_params,
                                         config=DetectorConfig())
        history[-1]["negatives"] = int((y == 0).sum())

    report = {"C": c, "cv_average_precision": {str(k): v for k, v in cv_scores.items()},
              "mining": history, "train_images": len(train_samples),
              "person_aspect": aspect, "train_seconds": round(time.time() - t0, 1)}
    return detector, report
