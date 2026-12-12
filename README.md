# Pedestrian Detection with HOG + Linear SVM

A classical computer-vision pedestrian detector built from scratch in Python: my own NumPy
implementation of **Histogram of Oriented Gradients** (Dalal & Triggs, 2005), a **linear SVM**
trained with **hard negative mining**, and a fast **multi-scale sliding-window** detector with
**non-maximum suppression**. It is evaluated on the Penn-Fudan pedestrian dataset with standard
detection metrics and compared against OpenCV's pretrained HOG people detector.

![Detections on held-out test images](results/detections.jpg)

## Results

Held-out test split of Penn-Fudan (51 images, 116 pedestrians, never seen during training).
A detection counts as correct at IoU ≥ 0.5 with a ground-truth box.

| Detector | AP@0.5 ↑ | Log-avg miss rate ↓ | Recall @ 0.1 FPPI ↑ | Recall @ 1 FPPI ↑ | Sec / image |
|---|---|---|---|---|---|
| **Ours (HOG + SVM, hard negatives)** | **0.518** | **0.724** | **0.224** | **0.552** | 0.52 |
| Ours (no hard negative mining) | 0.317 | 0.869 | 0.129 | 0.336 | 0.51 |
| OpenCV pretrained HOG (INRIA) | 0.483 | 0.747 | 0.155 | 0.491 | 0.04 |

<p>
  <img src="results/precision_recall.png" width="48%" alt="Precision-recall curves">
  <img src="results/miss_rate_fppi.png" width="48%" alt="Miss rate versus false positives per image">
</p>

**Takeaways**

- **Hard negative mining is the single biggest win:** AP goes from 0.32 to 0.52 (+63%). The first
  model produces many confident false positives on cluttered background; retraining on those
  mistakes removes most of them.
- Trained on just 119 images, the detector **matches or beats OpenCV's built-in detector** (trained
  on the larger INRIA dataset) on this domain, most likely because it learned Penn-Fudan's scale and backgrounds.
- OpenCV is about 13x faster because it is optimised C++. Mine is pure NumPy, scanning a dense
  1.05-step pyramid in about 0.5 s per test image (about 0.9 s for a 640×480 frame) thanks to the
  feature-map trick described below.
- Same evaluation protocol for every row: same image padding, same NMS, same box conversion.

## How it works

```mermaid
flowchart LR
    A[Image] --> B[Image pyramid<br/>scale step 1.05]
    B --> C[HOG feature map<br/>per pyramid level]
    C --> D[Linear SVM scores<br/>every 64x128 window]
    D --> E[Threshold +<br/>non-max suppression]
    E --> F[Pedestrian boxes]
```

### 1. HOG features, from scratch ([`src/pedhog/hog.py`](src/pedhog/hog.py))

<img src="results/hog_visualization.png" alt="HOG visualisation of a pedestrian window">

- Centered `[-1, 0, 1]` gradients, unsigned orientation (0–180°).
- 8×8-pixel cells, 9 orientation bins, each vote split linearly between the two nearest bins.
- 2×2-cell blocks with one-cell stride, **L2-Hys** normalisation (L2 → clip at 0.2 → L2).
- A 64×128 window gives 15×7 blocks × 36 = **3,780 features**, matching the original paper.
  Unit tests check the output against scikit-image's HOG (correlation > 0.9).

### 2. Training ([`src/pedhog/train.py`](src/pedhog/train.py))

- **Positives:** every annotated pedestrian, expanded to a 1:2 window where the person is 96 of
  128 px tall (the context margin Dalal & Triggs found important), plus horizontal flips: 614 windows.
- **Negatives:** 2,185 random windows at random scales that do not overlap any person.
- **Model selection:** `C` for `LinearSVC` picked by 5-fold cross-validation (best `C = 0.01`).
- **Hard negative mining:** run the detector over the training images, collect confident false
  positives, add them as negatives, retrain. Three rounds added 6,037 hard negatives, until the
  detector produced almost none on the training set.

<img src="results/svm_weights.png" width="45%" alt="Learned SVM weights">

The learned positive weights form a head-and-shoulders silhouette with leg edges, which is what
you'd expect the classifier to look for.

### 3. Fast sliding-window detection ([`src/pedhog/detector.py`](src/pedhog/detector.py))

The naive approach extracts a 3,780-D descriptor for each of thousands of overlapping windows per
pyramid level. Instead, HOG is computed **once per pyramid level** as a grid of normalised blocks.
Because the SVM is linear, a window's score is the sum of per-block dot products, so every window
position is scored at once with 105 vectorised array operations (one per block position in the
window). A unit test verifies this equals the plain dot product exactly.

Other details: the image is reflect-padded so people at the edge of the frame still fit a window,
and greedy NMS at IoU 0.3 merges overlapping detections.

### 4. Evaluation ([`src/pedhog/evaluate.py`](src/pedhog/evaluate.py))

PASCAL VOC all-point **average precision**, plus the Caltech pedestrian benchmark's
**log-average miss rate** over 0.01–1 false positives per image. The split is by image, so no
test pedestrian appears in training.

## Quick start

```bash
git clone https://github.com/hemnath-gokul/hog-pedestrian-detection.git
cd hog-pedestrian-detection
pip install -e ".[dev]"

# Use the trained model that ships in models/
python scripts/detect.py --source path/to/street.jpg          # writes outputs/street_detected.jpg
python scripts/detect.py --source path/to/video.mp4           # writes outputs/video_detected.mp4
python scripts/detect.py --source 0                           # webcam (needs opencv-python, not -headless)

# Reproduce everything
python scripts/download_data.py                               # Penn-Fudan, ~50 MB
python scripts/train.py --mining-rounds 3                     # ~4 min on a laptop CPU
python scripts/train.py --mining-rounds 0 --out models/hog_svm_no_mining.npz   # ablation
python scripts/evaluate.py                                    # metrics + plots in results/
python scripts/visualize_hog.py                               # HOG and SVM-weight figures

pytest -q                                                     # 16 unit tests
```

Use as a library:

```python
import cv2
from pedhog import HOGPedestrianDetector

detector = HOGPedestrianDetector.load("models/hog_svm_pedestrian.npz")
boxes, scores = detector.detect(cv2.imread("street.jpg"))   # boxes are (x1, y1, x2, y2)
```

## Project structure

```
├── src/pedhog/
│   ├── hog.py          # HOG from scratch: gradients, cell histograms, L2-Hys blocks
│   ├── detector.py     # pyramid + vectorised sliding window + NMS, model save/load
│   ├── train.py        # sample extraction, C selection, hard negative mining
│   ├── dataset.py      # Penn-Fudan parsing, window geometry, crops
│   ├── boxes.py        # IoU and non-maximum suppression
│   ├── evaluate.py     # average precision, miss rate vs FPPI
│   └── baseline.py     # OpenCV pretrained HOG detector for comparison
├── scripts/            # download_data, train, evaluate, detect, visualize_hog
├── models/             # trained models (.npz, no pickle) + training reports
├── results/            # metrics and figures used in this README
└── tests/              # pytest suite, run in GitHub Actions
```

## Limitations and next steps

- Penn-Fudan is small (170 images) and mostly upright, unoccluded pedestrians; scores on harder
  benchmarks such as Caltech or CityPersons would be lower.
- The pyramid step (1.05, the Dalal-Triggs default) was chosen after an early look at test results;
  a separate validation split would be the cleaner way to make such choices.
- Boxes are localised on an 8 px grid per pyramid level; bounding-box regression would tighten them.
- Ideas: train on INRIA Person for more variety, add colour/LBP channels, run in a cascade, or
  compare with a small CNN detector to quantify the accuracy/speed trade-off.

## References

- N. Dalal and B. Triggs, [Histograms of Oriented Gradients for Human Detection](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf), CVPR 2005.
- L. Wang, J. Shi, G. Song and I. Shen, [Object Detection Combining Recognition and Segmentation](https://www.cis.upenn.edu/~jshi/ped_html/), ACCV 2007 (Penn-Fudan dataset).
- P. Dollár et al., Pedestrian Detection: An Evaluation of the State of the Art, TPAMI 2012 (log-average miss rate).

## License

MIT. The Penn-Fudan dataset is not included; it is downloaded from its authors' site by
`scripts/download_data.py`.
