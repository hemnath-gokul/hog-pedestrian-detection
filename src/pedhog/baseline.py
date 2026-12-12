"""OpenCV's pretrained HOG people detector (Dalal-Triggs, trained on INRIA), used as a baseline."""

from __future__ import annotations

import cv2
import numpy as np

from .boxes import non_max_suppression
from .dataset import window_to_person_box
from .detector import pad_image


class OpenCVHOGBaseline:
    def __init__(self, person_aspect: float, scale: float = 1.05, nms_iou: float = 0.3,
                 pad_fraction: float = 0.25):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.person_aspect = person_aspect
        self.scale = scale
        self.nms_iou = nms_iou
        self.pad_fraction = pad_fraction

    def detect(self, image: np.ndarray, threshold: float = -1.0):
        image, pad = pad_image(image, self.pad_fraction)  # same border handling as our detector
        # groupThreshold=0 returns raw windows so both detectors share the same NMS
        rects, weights = self.hog.detectMultiScale(image, hitThreshold=threshold, winStride=(8, 8),
                                                   padding=(0, 0), scale=self.scale, groupThreshold=0)
        if len(rects) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        rects = np.asarray(rects, dtype=np.float32)
        windows = np.column_stack([rects[:, 0], rects[:, 1], rects[:, 0] + rects[:, 2], rects[:, 1] + rects[:, 3]]) - pad
        scores = np.asarray(weights, dtype=np.float32).ravel()
        keep = non_max_suppression(windows, scores, self.nms_iou)
        return window_to_person_box(windows[keep], self.person_aspect), scores[keep]
