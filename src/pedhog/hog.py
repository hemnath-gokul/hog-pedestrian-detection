"""Histogram of Oriented Gradients (HOG), implemented from scratch in NumPy.

Follows Dalal & Triggs, "Histograms of Oriented Gradients for Human Detection"
(CVPR 2005):

1. Centered [-1, 0, 1] gradients, no pre-smoothing.
2. Unsigned orientations (0-180 degrees) voted into 9 bins per 8x8 cell, with
   linear interpolation between neighbouring orientation bins.
3. Overlapping 2x2-cell blocks with a stride of one cell, L2-Hys normalised.

The key design choice is :func:`hog_feature_map`: it computes the normalised
block grid for a whole image once. Every 64x128 detection window is then just
a slice of that grid, so the sliding-window detector never recomputes HOG for
overlapping windows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HOGParams:
    """HOG configuration. Defaults match Dalal & Triggs' best pedestrian setup."""

    cell_size: int = 8          # pixels per cell side
    block_size: int = 2         # cells per block side
    n_bins: int = 9             # orientation bins over 0-180 degrees
    clip: float = 0.2           # L2-Hys clipping threshold
    eps: float = 1e-6

    @property
    def block_dim(self) -> int:
        return self.block_size * self.block_size * self.n_bins


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        # ITU-R BT.601 luma, input assumed BGR (OpenCV convention)
        img = 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]
    if img.max() > 1.0:
        img = img / 255.0
    return img


def compute_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return gradient magnitude and unsigned orientation in degrees [0, 180)."""
    img = _to_gray_float(image)
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    magnitude = np.hypot(gx, gy)
    orientation = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    return magnitude, orientation


def cell_histograms(magnitude: np.ndarray, orientation: np.ndarray,
                    params: HOGParams = HOGParams()) -> np.ndarray:
    """Vote gradients into per-cell orientation histograms.

    Returns an array of shape (cells_y, cells_x, n_bins).
    """
    cs, nb = params.cell_size, params.n_bins
    ny, nx = magnitude.shape[0] // cs, magnitude.shape[1] // cs
    mag = magnitude[: ny * cs, : nx * cs]
    ang = orientation[: ny * cs, : nx * cs]

    bin_width = 180.0 / nb
    # Bin centres sit at (k + 0.5) * bin_width; split each vote between the
    # two nearest centres (wrapping around 180 degrees).
    pos = ang / bin_width - 0.5
    lower = np.floor(pos)
    w_upper = pos - lower
    b0 = lower.astype(np.int64) % nb
    b1 = (b0 + 1) % nb

    hist = np.zeros((ny, nx, nb), dtype=np.float32)
    v0 = mag * (1.0 - w_upper)
    v1 = mag * w_upper
    for b in range(nb):
        votes = np.where(b0 == b, v0, 0.0) + np.where(b1 == b, v1, 0.0)
        hist[..., b] = votes.reshape(ny, cs, nx, cs).sum(axis=(1, 3))
    return hist


def normalize_blocks(hist: np.ndarray, params: HOGParams = HOGParams()) -> np.ndarray:
    """Group cells into overlapping blocks and apply L2-Hys normalisation.

    Returns an array of shape (blocks_y, blocks_x, block_dim).
    """
    bs = params.block_size
    ny, nx, nb = hist.shape
    by, bx = ny - bs + 1, nx - bs + 1
    if by <= 0 or bx <= 0:
        return np.zeros((0, 0, params.block_dim), dtype=np.float32)

    blocks = np.empty((by, bx, bs, bs, nb), dtype=np.float32)
    for i in range(bs):
        for j in range(bs):
            blocks[:, :, i, j, :] = hist[i:i + by, j:j + bx, :]
    blocks = blocks.reshape(by, bx, -1)

    # L2-Hys: L2 normalise, clip large values, renormalise
    blocks /= np.sqrt(np.sum(blocks ** 2, axis=-1, keepdims=True) + params.eps ** 2)
    np.minimum(blocks, params.clip, out=blocks)
    blocks /= np.sqrt(np.sum(blocks ** 2, axis=-1, keepdims=True) + params.eps ** 2)
    return blocks


def hog_feature_map(image: np.ndarray, params: HOGParams = HOGParams()) -> np.ndarray:
    """Dense HOG block grid for a whole image: (blocks_y, blocks_x, block_dim)."""
    mag, ang = compute_gradients(image)
    return normalize_blocks(cell_histograms(mag, ang, params), params)


def hog_descriptor(window: np.ndarray, params: HOGParams = HOGParams()) -> np.ndarray:
    """Flat HOG descriptor for one window (3780-D for a 64x128 window)."""
    return hog_feature_map(window, params).ravel()


def window_blocks(window_size: tuple[int, int], params: HOGParams = HOGParams()) -> tuple[int, int]:
    """Number of blocks (rows, cols) covered by a (width, height) window."""
    w, h = window_size
    return (h // params.cell_size - params.block_size + 1,
            w // params.cell_size - params.block_size + 1)
