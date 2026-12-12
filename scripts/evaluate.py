"""Evaluate the trained detector on the held-out test images and compare with OpenCV's HOG.

Writes results/metrics.json, results/metrics.md and the plots used in the README.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pedhog.baseline import OpenCVHOGBaseline  # noqa: E402
from pedhog.dataset import load_penn_fudan, train_test_split  # noqa: E402
from pedhog.detector import HOGPedestrianDetector  # noqa: E402
from pedhog.evaluate import detection_curve  # noqa: E402

COLORS = {"Ours (HOG + SVM, hard negatives)": "#2563eb", "Ours (no hard negative mining)": "#93c5fd",
          "OpenCV pretrained HOG (INRIA)": "#ea580c"}


def run(detector, samples, threshold):
    preds, times = [], []
    for s in samples:
        img = s.load()
        t = time.perf_counter()
        preds.append(detector.detect(img, threshold=threshold))
        times.append(time.perf_counter() - t)
    return preds, float(np.mean(times))


def summarise(name, curve, seconds, operating_threshold):
    # Operating point: the detection threshold the detector ships with
    op = curve.scores > operating_threshold
    tp = int(round(curve.recall[op][-1] * curve.n_gt)) if op.any() else 0
    n_det = int(op.sum())
    return {"name": name,
            "average_precision": round(curve.average_precision, 4),
            "log_average_miss_rate": round(curve.log_average_miss_rate, 4),
            "recall_at_0.1_fppi": round(curve.recall_at_fppi(0.1), 4),
            "recall_at_1_fppi": round(curve.recall_at_fppi(1.0), 4),
            "operating_threshold": operating_threshold,
            "precision_at_threshold": round(tp / max(n_det, 1), 4),
            "recall_at_threshold": round(tp / curve.n_gt, 4),
            "seconds_per_image": round(seconds, 3)}


def plot_curves(curves, out_dir):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, c in curves.items():
        ax.plot(c.recall, c.precision, label=f"{name}  (AP {c.average_precision:.2f})", color=COLORS[name], lw=2)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall, Penn-Fudan test split (IoU 0.5)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "precision_recall.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, c in curves.items():
        ax.loglog(np.maximum(c.fppi, 1e-3), c.miss_rate,
                  label=f"{name}  (LAMR {c.log_average_miss_rate:.2f})", color=COLORS[name], lw=2)
    ax.set(xlabel="False positives per image", ylabel="Miss rate", xlim=(1e-2, 10), ylim=(0.01, 1),
           title="Miss rate vs FPPI (lower is better)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "miss_rate_fppi.png", dpi=150)
    plt.close(fig)


def detection_grid(samples, preds, base_preds, threshold, base_threshold, out_path, n=6):
    tiles = []
    for s, (boxes, scores), (bboxes, bscores) in list(zip(samples, preds, base_preds))[:n]:
        img = s.load()
        for g in s.boxes.astype(int):
            cv2.rectangle(img, tuple(g[:2]), tuple(g[2:]), (80, 200, 80), 2)
        for b, sc in zip(bboxes.astype(int), bscores):
            if sc > base_threshold:
                cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (12, 88, 234), 2)
        for b, sc in zip(boxes.astype(int), scores):
            if sc > threshold:
                cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (235, 99, 37), 3)
                cv2.putText(img, f"{sc:.2f}", (b[0], max(b[1] - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (235, 99, 37), 2)
        scale = 360 / img.shape[0]
        tiles.append(cv2.resize(img, (int(img.shape[1] * scale), 360)))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for r in rows]
    legend = np.full((40, width, 3), 255, np.uint8)
    x = 10
    for text, color in [("Ground truth", (80, 200, 80)), ("Ours (HOG + SVM)", (235, 99, 37)),
                        ("OpenCV pretrained HOG", (12, 88, 234))]:
        cv2.rectangle(legend, (x, 12), (x + 26, 28), color, 3)
        cv2.putText(legend, text, (x + 34, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
        x += 60 + 12 * len(text)
    cv2.imwrite(str(out_path), np.vstack([legend] + rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/PennFudanPed")
    parser.add_argument("--model", default="models/hog_svm_pedestrian.npz")
    parser.add_argument("--no-mining-model", default="models/hog_svm_no_mining.npz",
                        help="optional ablation model; skipped if missing")
    parser.add_argument("--out", default="results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    _, test = train_test_split(load_penn_fudan(args.data), seed=args.seed)
    gt = [s.boxes for s in test]
    print(f"Evaluating on {len(test)} test images, {sum(len(g) for g in gt)} pedestrians")

    ours = HOGPedestrianDetector.load(args.model)
    baseline = OpenCVHOGBaseline(person_aspect=ours.person_aspect)

    detectors = [("Ours (HOG + SVM, hard negatives)", ours, -1.0, ours.config.threshold)]
    if Path(args.no_mining_model).exists():
        ablation = HOGPedestrianDetector.load(args.no_mining_model)
        detectors.append(("Ours (no hard negative mining)", ablation, -1.0, ablation.config.threshold))
    detectors.append(("OpenCV pretrained HOG (INRIA)", baseline, -1.0, 0.0))

    curves, rows, all_preds = {}, [], {}
    for name, det, low_thr, op_thr in detectors:
        preds, secs = run(det, test, low_thr)
        curves[name] = detection_curve(preds, gt)
        all_preds[name] = preds
        rows.append(summarise(name, curves[name], secs, op_thr))
        print(json.dumps(rows[-1]))

    plot_curves(curves, out)
    detection_grid(test, all_preds[detectors[0][0]], all_preds["OpenCV pretrained HOG (INRIA)"],
                   ours.config.threshold, 0.0, out / "detections.jpg")

    (out / "metrics.json").write_text(json.dumps(rows, indent=2))
    lines = ["| Detector | AP@0.5 | Log-avg miss rate | Recall @ 0.1 FPPI | Recall @ 1 FPPI | Sec / image |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['average_precision']:.3f} | {r['log_average_miss_rate']:.3f} | "
                     f"{r['recall_at_0.1_fppi']:.3f} | {r['recall_at_1_fppi']:.3f} | {r['seconds_per_image']:.2f} |")
    (out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
