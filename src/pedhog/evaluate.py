"""Detection metrics: PASCAL VOC average precision and log-average miss rate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boxes import iou


@dataclass
class DetectionCurve:
    precision: np.ndarray
    recall: np.ndarray
    fppi: np.ndarray            # false positives per image
    miss_rate: np.ndarray
    scores: np.ndarray
    n_gt: int
    n_images: int

    @property
    def average_precision(self) -> float:
        """VOC 2010+ all-point interpolated AP."""
        r = np.concatenate([[0.0], self.recall, [1.0]])
        p = np.concatenate([[0.0], self.precision, [0.0]])
        p = np.maximum.accumulate(p[::-1])[::-1]
        idx = np.nonzero(r[1:] != r[:-1])[0]
        return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))

    @property
    def log_average_miss_rate(self) -> float:
        """Caltech-style LAMR: geometric mean miss rate at 9 FPPI points in [1e-2, 1e0]."""
        refs = np.logspace(-2, 0, 9)
        mr = []
        for ref in refs:
            below = np.nonzero(self.fppi <= ref)[0]
            mr.append(self.miss_rate[below[-1]] if len(below) else 1.0)
        return float(np.exp(np.mean(np.log(np.maximum(mr, 1e-10)))))

    def recall_at_fppi(self, ref: float) -> float:
        below = np.nonzero(self.fppi <= ref)[0]
        return float(self.recall[below[-1]]) if len(below) else 0.0


def match_detections(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """Greedy matching by descending score. Returns a true-positive flag per prediction."""
    order = np.argsort(-pred_scores)
    tp = np.zeros(len(pred_boxes), dtype=bool)
    used = np.zeros(len(gt_boxes), dtype=bool)
    for i in order:
        if len(gt_boxes) == 0:
            break
        overlaps = iou(pred_boxes[i], gt_boxes)
        overlaps[used] = -1
        j = int(np.argmax(overlaps))
        if overlaps[j] >= iou_threshold:
            tp[i] = True
            used[j] = True
    return tp


def detection_curve(predictions, ground_truth, iou_threshold=0.5) -> DetectionCurve:
    """predictions: list of (boxes, scores) per image; ground_truth: list of boxes."""
    all_scores, all_tp = [], []
    n_gt = 0
    for (boxes, scores), gt in zip(predictions, ground_truth):
        n_gt += len(gt)
        all_scores.append(scores)
        all_tp.append(match_detections(boxes, scores, gt, iou_threshold))
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    tp = np.concatenate(all_tp) if all_tp else np.zeros(0, bool)
    order = np.argsort(-scores)
    scores, tp = scores[order], tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    n_images = len(ground_truth)
    return DetectionCurve(precision, recall, cfp / n_images, 1 - recall, scores, n_gt, n_images)
