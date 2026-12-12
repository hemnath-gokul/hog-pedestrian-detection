import numpy as np
import pytest
from skimage.feature import hog as skimage_hog

from pedhog.hog import HOGParams, cell_histograms, compute_gradients, hog_descriptor, hog_feature_map


def random_window(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (128, 64), dtype=np.uint8)


def test_descriptor_length_matches_dalal_triggs():
    assert hog_descriptor(random_window()).shape == (3780,)  # 15 x 7 blocks x 36


def test_orientation_is_unsigned():
    _, ang = compute_gradients(random_window())
    assert ang.min() >= 0 and ang.max() < 180


def test_vertical_edge_votes_into_horizontal_gradient_bin():
    img = np.zeros((16, 16), np.float32)
    img[:, 8:] = 1.0                      # vertical edge -> gradient points along x (0 degrees)
    hist = cell_histograms(*compute_gradients(img))
    total = hist.sum(axis=(0, 1))
    # 0 degrees sits on the border between bin 0 (0-20) and bin 8 (160-180)
    assert total[0] + total[8] == pytest.approx(total.sum())


def test_votes_conserve_gradient_magnitude():
    mag, ang = compute_gradients(random_window(1))
    hist = cell_histograms(mag, ang)
    assert hist.sum() == pytest.approx(mag.sum(), rel=1e-4)


def test_blocks_are_l2_hys_normalised():
    blocks = hog_feature_map(random_window(2))
    norms = np.linalg.norm(blocks, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    assert blocks.min() >= 0 and blocks.max() < 1


def test_close_to_scikit_image_reference():
    img = random_window(3).astype(np.float32)
    ours = hog_descriptor(img)
    ref = skimage_hog(img / 255.0, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                      block_norm="L2-Hys", feature_vector=True)
    assert ours.shape == ref.shape
    assert np.corrcoef(ours, ref)[0, 1] > 0.9


def test_window_slice_of_feature_map_equals_window_descriptor():
    """The detector's core trick: a window's descriptor is a slice of the image-level map."""
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, (256, 192), dtype=np.uint8)
    fmap = hog_feature_map(image)
    y, x = 3, 5                            # block offsets (cell-aligned window at 40, 24 px)
    window = image[y * 8:y * 8 + 128, x * 8:x * 8 + 64]
    # Interior gradients match; only the window's 1-pixel border differs, so compare interior blocks
    sliced = fmap[y:y + 15, x:x + 7][1:-1, 1:-1]
    direct = hog_feature_map(window)[1:-1, 1:-1]
    assert np.allclose(sliced, direct, atol=1e-5)


def test_params_block_dim():
    assert HOGParams().block_dim == 36
