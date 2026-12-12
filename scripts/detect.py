"""Run the pedestrian detector on an image, a folder of images, a video file or a webcam.

Examples:
    python scripts/detect.py --source street.jpg
    python scripts/detect.py --source images/ --out outputs/
    python scripts/detect.py --source walk.mp4 --out outputs/walk_detected.mp4
    python scripts/detect.py --source 0              # webcam (needs opencv-python with GUI)
"""

import argparse
import time
from pathlib import Path

import cv2

from pedhog.detector import HOGPedestrianDetector

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def draw(image, boxes, scores):
    for (x1, y1, x2, y2), score in zip(boxes.astype(int), scores):
        cv2.rectangle(image, (x1, y1), (x2, y2), (235, 99, 37), 2)
        cv2.putText(image, f"person {score:.2f}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (235, 99, 37), 1, cv2.LINE_AA)
    return image


def process_frame(detector, frame, threshold, max_width):
    scale = min(1.0, max_width / frame.shape[1]) if max_width else 1.0
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    boxes, scores = detector.detect(small, threshold=threshold)
    return draw(frame, boxes / scale, scores), len(boxes)


def run_images(detector, paths, out_dir, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"skip (unreadable): {path}")
            continue
        t = time.perf_counter()
        result, n = process_frame(detector, image, args.threshold, args.max_width)
        target = out_dir / f"{path.stem}_detected{path.suffix}"
        cv2.imwrite(str(target), result)
        print(f"{path.name}: {n} pedestrian(s) in {time.perf_counter() - t:.2f}s -> {target}")


def run_video(detector, source, out_path, args):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source {source!r}")
    writer = None
    frames, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result, _ = process_frame(detector, frame, args.threshold, args.max_width)
        frames += 1
        if out_path:
            if writer is None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (result.shape[1], result.shape[0]))
            writer.write(result)
        if args.show:
            cv2.imshow("pedestrians", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    elapsed = time.perf_counter() - t0
    print(f"{frames} frames, {frames / max(elapsed, 1e-9):.1f} FPS" + (f" -> {out_path}" if out_path else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="image, folder, video file, or webcam index")
    parser.add_argument("--model", default="models/hog_svm_pedestrian.npz")
    parser.add_argument("--out", default="outputs", help="output folder (images) or file (video)")
    parser.add_argument("--threshold", type=float, default=0.0, help="SVM score threshold")
    parser.add_argument("--max-width", type=int, default=640, help="downscale wider frames for speed (0 = off)")
    parser.add_argument("--show", action="store_true", help="display video frames in a window")
    args = parser.parse_args()

    detector = HOGPedestrianDetector.load(args.model)
    src = Path(args.source)
    if args.source.isdigit():
        run_video(detector, int(args.source), None, argparse.Namespace(**{**vars(args), "show": True}))
    elif src.is_dir():
        run_images(detector, sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS), Path(args.out), args)
    elif src.suffix.lower() in VIDEO_EXTS:
        out = Path(args.out)
        run_video(detector, str(src), out if out.suffix else out / f"{src.stem}_detected.mp4", args)
    else:
        run_images(detector, [src], Path(args.out), args)


if __name__ == "__main__":
    main()
