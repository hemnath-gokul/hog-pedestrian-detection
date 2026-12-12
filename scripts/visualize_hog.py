"""Figures that explain the model: HOG of a pedestrian and the learned SVM weights."""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.feature import hog as skimage_hog  # noqa: E402

from pedhog.dataset import crop_window, load_penn_fudan, person_box_to_window, train_test_split  # noqa: E402
from pedhog.detector import HOGPedestrianDetector  # noqa: E402
from pedhog.hog import HOGParams, cell_histograms, compute_gradients  # noqa: E402


def glyph_image(cell_hist: np.ndarray, cell: int = 16) -> np.ndarray:
    """Draw each cell's histogram as oriented line segments (edge direction = gradient + 90 deg)."""
    ny, nx, nb = cell_hist.shape
    canvas = np.zeros((ny * cell, nx * cell), np.float32)
    peak = cell_hist.max() or 1.0
    for y in range(ny):
        for x in range(nx):
            cy, cx = y * cell + cell / 2, x * cell + cell / 2
            for b in range(nb):
                theta = np.deg2rad((b + 0.5) * 180 / nb + 90)
                dx, dy = np.cos(theta) * cell / 2, np.sin(theta) * cell / 2
                strength = float(np.sqrt(cell_hist[y, x, b] / peak))  # sqrt for visibility
                if strength > 0:
                    cv2.line(canvas, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)),
                             strength, 1, cv2.LINE_AA)
    return canvas


def weights_to_cells(weights: np.ndarray, params: HOGParams, sign: int) -> np.ndarray:
    """Average the block weights back onto cells (each cell appears in up to 4 blocks)."""
    w = weights.reshape(15, 7, params.block_size, params.block_size, params.n_bins)
    w = np.clip(sign * w, 0, None)
    cells = np.zeros((16, 8, params.n_bins))
    for i in range(params.block_size):
        for j in range(params.block_size):
            cells[i:i + 15, j:j + 7] += w[:, :, i, j]
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/PennFudanPed")
    parser.add_argument("--model", default="models/hog_svm_pedestrian.npz")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = HOGParams()

    train, _ = train_test_split(load_penn_fudan(args.data))
    sample = train[0]
    window = crop_window(sample.load(), person_box_to_window(sample.boxes[0]))
    mag, ang = compute_gradients(window)
    hist = cell_histograms(mag, ang, params)
    _, sk_vis = skimage_hog(cv2.cvtColor(window, cv2.COLOR_BGR2GRAY), orientations=9, pixels_per_cell=(8, 8),
                            cells_per_block=(2, 2), visualize=True)

    fig, axes = plt.subplots(1, 4, figsize=(9, 4.6))
    panels = [(cv2.cvtColor(window, cv2.COLOR_BGR2RGB), "64x128 window", None),
              (mag, "Gradient magnitude", "gray"),
              (glyph_image(hist), "Our HOG (cell histograms)", "gray"),
              (sk_vis, "scikit-image HOG (reference)", "gray")]
    for ax, (img, title, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "hog_visualization.png", dpi=150)
    plt.close(fig)

    detector = HOGPedestrianDetector.load(args.model)
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 4.6))
    for ax, sign, title in [(axes[0], 1, "Positive SVM weights\n(evidence for a person)"),
                            (axes[1], -1, "Negative SVM weights\n(evidence against)")]:
        ax.imshow(glyph_image(weights_to_cells(detector.weights, params, sign)), cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "svm_weights.png", dpi=150)
    plt.close(fig)
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
