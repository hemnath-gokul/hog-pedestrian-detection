"""Penn-Fudan pedestrian dataset loading and training-sample extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .boxes import iou

WINDOW = (64, 128)          # detection window (width, height)
PERSON_HEIGHT = 96          # person height inside the 128 px window (Dalal & Triggs margin)

_BOX_RE = re.compile(r"\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)")


@dataclass
class Sample:
    image_path: Path
    boxes: np.ndarray       # (N, 4) x1, y1, x2, y2

    def load(self) -> np.ndarray:
        img = cv2.imread(str(self.image_path))
        if img is None:
            raise FileNotFoundError(self.image_path)
        return img


def parse_annotation(path: Path) -> np.ndarray:
    boxes = []
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if line.startswith("Bounding box"):
            m = _BOX_RE.search(line)
            if m:
                x1, y1, x2, y2 = map(int, m.groups())
                boxes.append([x1 - 1, y1 - 1, x2, y2])  # 1-based -> 0-based
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def load_penn_fudan(root: str | Path) -> list[Sample]:
    root = Path(root)
    samples = []
    for ann in sorted((root / "Annotation").glob("*.txt")):
        img = root / "PNGImages" / (ann.stem + ".png")
        samples.append(Sample(img, parse_annotation(ann)))
    if not samples:
        raise FileNotFoundError(f"No annotations found under {root}. Run scripts/download_data.py first.")
    return samples


def train_test_split(samples: list[Sample], test_fraction: float = 0.3,
                     seed: int = 42) -> tuple[list[Sample], list[Sample]]:
    """Split by image (never by window) so no test pedestrian leaks into training."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(samples))
    n_test = int(round(len(samples) * test_fraction))
    test = [samples[i] for i in sorted(idx[:n_test])]
    train = [samples[i] for i in sorted(idx[n_test:])]
    return train, test


def person_box_to_window(box: np.ndarray) -> np.ndarray:
    """Expand a tight person box to the 1:2 detection window with context margin."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = (y2 - y1) * WINDOW[1] / PERSON_HEIGHT
    w = h * WINDOW[0] / WINDOW[1]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def window_to_person_box(window: np.ndarray, aspect: float) -> np.ndarray:
    """Inverse of :func:`person_box_to_window`. ``aspect`` is mean person width/height."""
    window = np.asarray(window, dtype=np.float32).reshape(-1, 4)
    cx = (window[:, 0] + window[:, 2]) / 2
    cy = (window[:, 1] + window[:, 3]) / 2
    h = (window[:, 3] - window[:, 1]) * PERSON_HEIGHT / WINDOW[1]
    w = h * aspect
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def crop_window(image: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Crop ``window`` (may extend past the border) and resize to 64x128."""
    x1, y1, x2, y2 = np.round(window).astype(int)
    h, w = image.shape[:2]
    pad = max(0, -x1, -y1, x2 - w, y2 - h)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    crop = image[y1:y2, x1:x2]
    return cv2.resize(crop, WINDOW, interpolation=cv2.INTER_AREA)


def positive_windows(samples: list[Sample], flip: bool = True) -> list[np.ndarray]:
    crops = []
    for s in samples:
        img = s.load()
        for box in s.boxes:
            crop = crop_window(img, person_box_to_window(box))
            crops.append(crop)
            if flip:
                crops.append(cv2.flip(crop, 1))
    return crops


def random_negative_windows(samples: list[Sample], per_image: int = 20,
                            max_iou: float = 0.1, seed: int = 0) -> list[np.ndarray]:
    """Random windows at random scales that do not overlap any annotated person."""
    rng = np.random.default_rng(seed)
    crops = []
    for s in samples:
        img = s.load()
        h, w = img.shape[:2]
        gt_windows = np.array([person_box_to_window(b) for b in s.boxes]).reshape(-1, 4)
        found, tries = 0, 0
        while found < per_image and tries < per_image * 50:
            tries += 1
            win_h = rng.uniform(WINDOW[1], h)
            win_w = win_h * WINDOW[0] / WINDOW[1]
            if win_w > w:
                continue
            x1 = rng.uniform(0, w - win_w)
            y1 = rng.uniform(0, h - win_h)
            cand = np.array([x1, y1, x1 + win_w, y1 + win_h], dtype=np.float32)
            if len(gt_windows) and iou(cand, gt_windows).max() > max_iou:
                continue
            crops.append(crop_window(img, cand))
            found += 1
    return crops


def mean_person_aspect(samples: list[Sample]) -> float:
    boxes = np.concatenate([s.boxes for s in samples])
    return float(np.mean((boxes[:, 2] - boxes[:, 0]) / (boxes[:, 3] - boxes[:, 1])))
