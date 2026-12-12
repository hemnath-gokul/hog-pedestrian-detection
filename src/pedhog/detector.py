"""Multi-scale sliding-window pedestrian detector (HOG + linear SVM)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .boxes import non_max_suppression
from .dataset import WINDOW, window_to_person_box
from .hog import HOGParams, hog_feature_map, window_blocks


def pad_image(image: np.ndarray, fraction: float) -> tuple[np.ndarray, int]:
    """Reflect-pad all sides by ``fraction`` of the longer image side.

    Pedestrians close to the top or bottom edge would otherwise never fit in a
    window, because the window includes a context margin around the person.
    Training crops that cross the border are padded the same way.
    """
    pad = int(round(fraction * max(image.shape[:2])))
    if pad == 0:
        return image, 0
    return cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT_101), pad


@dataclass
class DetectorConfig:
    scale_step: float = 1.05        # image pyramid ratio between levels (Dalal & Triggs)
    max_scale: float | None = None  # largest downscale factor (None = until image < window)
    threshold: float = 0.0          # SVM decision threshold
    nms_iou: float = 0.3
    stride_cells: int = 1           # window stride in cells (1 cell = 8 px)
    pad_fraction: float = 0.25      # reflect-pad the image so people near the border still fit a window


@dataclass
class HOGPedestrianDetector:
    """Linear SVM over HOG features, applied densely over an image pyramid.

    Because the classifier is linear, the window score is the sum of
    per-block dot products. ``_score_map`` evaluates every window position of
    a pyramid level with 105 vectorised array multiplies instead of
    extracting thousands of 3780-D descriptors.
    """

    weights: np.ndarray                     # (3780,)
    bias: float
    person_aspect: float = 0.41             # mean width / height of training boxes
    hog_params: HOGParams = field(default_factory=HOGParams)
    config: DetectorConfig = field(default_factory=DetectorConfig)

    def __post_init__(self):
        by, bx = window_blocks(WINDOW, self.hog_params)
        self.weights = np.asarray(self.weights, dtype=np.float32)
        self._w = self.weights.reshape(by, bx, self.hog_params.block_dim)

    # ------------------------------------------------------------------ scoring
    def _score_map(self, feature_map: np.ndarray) -> np.ndarray:
        by, bx, _ = self._w.shape
        ny = feature_map.shape[0] - by + 1
        nx = feature_map.shape[1] - bx + 1
        if ny <= 0 or nx <= 0:
            return np.zeros((0, 0), dtype=np.float32)
        scores = np.full((ny, nx), self.bias, dtype=np.float32)
        for i in range(by):
            for j in range(bx):
                scores += feature_map[i:i + ny, j:j + nx] @ self._w[i, j]
        return scores

    def score_windows(self, image: np.ndarray, threshold: float | None = None):
        """All windows above ``threshold`` across the pyramid, before NMS.

        Returns (windows (N, 4) in original-image pixels, scores (N,)).
        """
        thr = self.config.threshold if threshold is None else threshold
        cs = self.hog_params.cell_size
        stride = self.config.stride_cells
        image, pad = pad_image(image, self.config.pad_fraction)
        h, w = image.shape[:2]
        windows, scores = [], []
        scale = 1.0
        while True:
            if self.config.max_scale and scale > self.config.max_scale:
                break
            sh, sw = int(h / scale), int(w / scale)
            if sh < WINDOW[1] or sw < WINDOW[0]:
                break
            level = image if scale == 1.0 else cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
            smap = self._score_map(hog_feature_map(level, self.hog_params))[::stride, ::stride]
            ys, xs = np.nonzero(smap > thr)
            if len(ys):
                x1 = xs * stride * cs * scale
                y1 = ys * stride * cs * scale
                windows.append(np.stack([x1, y1, x1 + WINDOW[0] * scale, y1 + WINDOW[1] * scale], axis=1))
                scores.append(smap[ys, xs])
            scale *= self.config.scale_step
        if not windows:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        windows = np.concatenate(windows).astype(np.float32) - pad
        return windows, np.concatenate(scores).astype(np.float32)

    def detect(self, image: np.ndarray, threshold: float | None = None,
               return_windows: bool = False):
        """Detect pedestrians. Returns (person boxes (N, 4), scores (N,))."""
        windows, scores = self.score_windows(image, threshold)
        keep = non_max_suppression(windows, scores, self.config.nms_iou)
        windows, scores = windows[keep], scores[keep]
        if return_windows:
            return windows, scores
        return window_to_person_box(windows, self.person_aspect), scores

    # -------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        """Save as .npz (plain arrays + JSON metadata; no pickle)."""
        meta = {"bias": float(self.bias), "person_aspect": self.person_aspect,
                "hog_params": asdict(self.hog_params), "config": asdict(self.config)}
        np.savez_compressed(path, weights=self.weights, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "HOGPedestrianDetector":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            weights = data["weights"]
        return cls(weights=weights, bias=meta["bias"], person_aspect=meta["person_aspect"],
                   hog_params=HOGParams(**meta["hog_params"]),
                   config=DetectorConfig(**meta["config"]))
