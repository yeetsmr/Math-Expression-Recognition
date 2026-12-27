"""Measure CPU latency on the bundled clean synthetic benchmark.

Run from the project root with python profile_pipeline.py --out timing.csv.
Each CSV row records one image in one pass. Summary quantiles use the median
of each image's three elapsed times, then linear percentiles over the images.

Time starts after file reading and JPEG decoding. Vision includes page handling,
normalization, Otsu thresholding, segmentation, crop fitting and the overlay.
CNN and HOG + SVM operate sequentially on the same crops. Both include input
preparation and decoding their class scores. Total includes evaluating both
predicted expressions, the intervening timer calls and normal Python overhead.
Model loading, disk I/O, UI, export and summary calculations are excluded.
"""

import argparse
import csv
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

# Set thread limits before importing either numerical library.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if not (ROOT / "recognition.py").is_file():
    ROOT = Path.cwd()
    sys.path.insert(0, str(ROOT))

from arithmetic import evaluate
from recognition import Recognizer
from vision import analyze


def solve(expression):
    try:
        return str(evaluate(expression))
    except ValueError:
        return "invalid"


def measure(image, reader):
    start = perf_counter_ns()
    analysis = analyze(image, method="otsu", ink="auto")
    segmented = perf_counter_ns()
    cnn = reader.predict(analysis.symbols, "cnn")
    classified = perf_counter_ns()
    svm = reader.predict(analysis.symbols, "svm")
    recognized = perf_counter_ns()
    cnn_answer, svm_answer = solve(cnn), solve(svm)
    finish = perf_counter_ns()
    return {
        "width": image.shape[1], "height": image.shape[0],
        "rectified": int(analysis.rectified), "boxes": len(analysis.boxes),
        "cnn": cnn, "svm": svm, "cnn_answer": cnn_answer, "svm_answer": svm_answer,
        "vision_ms": (segmented - start) / 1e6,
        "cnn_ms": (classified - segmented) / 1e6,
        "hog_svm_ms": (recognized - classified) / 1e6,
        "arithmetic_ms": (finish - recognized) / 1e6,
        "total_ms": (finish - start) / 1e6,
    }


def load_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("timing.csv"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    reader = Recognizer()
    reader.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    reader.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    source = ROOT / "benchmark"
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        samples = [row for row in csv.DictReader(file) if row["condition"] == "clean"]
    if not samples:
        parser.error("The manifest contains no clean images.")
    print(platform.platform(), "Python", platform.python_version(),
          "OpenCV", cv2.__version__, "NumPy", np.__version__)
    print(f"OpenCV threads: {cv2.getNumThreads()}, OpenCL: {cv2.ocl.useOpenCL()}")
    for row in samples[:6]:
        measure(load_image(source / row["file"]), reader)

    records = []
    for repetition in range(1, 4):
        for row in samples:
            image = load_image(source / row["file"])
            result = measure(image, reader)
            records.append(dict(repetition=repetition, file=row["file"],
                                truth=row["expression"], **result))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(samples)} images, 3 passes, {len(records)} rows")
    for key in records[0]:
        if key.endswith("_ms"):
            values = np.array([record[key] for record in records]).reshape(3, -1)
            medians = np.median(values, axis=0)
            p50, p95 = np.percentile(medians, [50, 95], method="linear")
            print(f"{key:<16} median {p50:.6f}  p95 {p95:.6f}")


if __name__ == "__main__":
    main()
