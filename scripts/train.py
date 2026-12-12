"""Train the HOG + linear SVM pedestrian detector on Penn-Fudan."""

import argparse
import json
import logging
from pathlib import Path

from pedhog.dataset import load_penn_fudan, train_test_split
from pedhog.train import TrainConfig, train_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/PennFudanPed")
    parser.add_argument("--out", default="models/hog_svm_pedestrian.npz")
    parser.add_argument("--mining-rounds", type=int, default=2)
    parser.add_argument("--negatives-per-image", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    train, test = train_test_split(load_penn_fudan(args.data), seed=args.seed)
    logging.info("Split: %d train images, %d test images", len(train), len(test))
    cfg = TrainConfig(mining_rounds=args.mining_rounds,
                      negatives_per_image=args.negatives_per_image, seed=args.seed)
    detector, report = train_detector(train, cfg)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    detector.save(out)
    report_path = out.with_name(out.stem + "_report.json")
    report_path.write_text(json.dumps(report, indent=2))
    logging.info("Saved model to %s and report to %s", out, report_path)


if __name__ == "__main__":
    main()
