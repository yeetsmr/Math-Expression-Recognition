"""Reproduce the paired comparison, preprocessing ablation and class metrics in the report."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from unittest.mock import patch
import zlib

import cv2
import numpy as np

from evaluate import read_manifest, variants, write_csv
from recognition import LABELS, Recognizer
import vision


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "benchmark_results"


def paired_results():
    """Keep all five versions of an expression together in the resampling unit."""
    paired = defaultdict(dict)
    with (RESULTS / "predictions.csv").open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["method"] == "otsu":
                paired[row["file"], row["condition"]][row["model"]] = int(row["exact"])
    groups = defaultdict(list)
    wins = Counter()
    for (name, _), pair in paired.items():
        cnn, svm = pair["cnn"], pair["svm"]
        wins[("both", "cnn", "svm", "neither")[(1 - cnn) * 2 + (1 - svm)]] += 1
        groups[name].append(cnn - svm)
    if any(len(group) != 5 for group in groups.values()):
        raise ValueError("Run evaluate.py on the benchmark with --augment first.")
    differences = np.array([np.mean(group) for group in groups.values()])
    rng = np.random.default_rng(471)
    bootstraps = rng.choice(differences, size=(10000, len(differences))).mean(axis=1)
    return {"paired_counts": dict(wins), "mean_difference": float(differences.mean()),
            "percentile_95": np.percentile(bootstraps, [2.5, 97.5]).tolist()}


def class_metrics():
    rows = []
    for model in ("cnn", "svm"):
        path = ROOT / "models" / f"{model}_confusion.csv"
        with path.open(encoding="utf-8-sig") as file:
            table = list(csv.reader(file))
        counts = np.array([row[1:] for row in table[1:]], dtype=int)
        for i, label in enumerate(LABELS):
            support = int(counts[i].sum())
            assigned = int(counts[:, i].sum())
            correct = int(counts[i, i])
            rows.append(dict(model=model, label=label, support=support, correct=correct,
                             precision=correct / max(assigned, 1), recall=correct / max(support, 1),
                             f1=2 * correct / max(assigned + support, 1)))
    write_csv(RESULTS / "class_metrics.csv", rows)
    return {m: float(np.mean([r["f1"] for r in rows if r["model"] == m])) for m in ("cnn", "svm")}


def grayscale_only(paper, ink):
    """Same initial blur, bypass both background division and ink/grid suppression."""
    return cv2.GaussianBlur(cv2.cvtColor(paper, cv2.COLOR_BGR2GRAY), (3, 3), 0.7)


def ablation():
    reader = Recognizer()
    manifest = ROOT / "benchmark" / "manifest.csv"
    rows = []
    counts = Counter()
    for name, truth, condition in read_manifest(manifest, LABELS):
        image = cv2.imdecode(np.fromfile(manifest.parent / name, np.uint8), cv2.IMREAD_COLOR)
        frames = variants(image, condition, True, 42 + zlib.crc32(name.encode()))
        for kind, frame in frames:
            if kind not in ("clean", "shadow"):
                break
            for mode, fn in (("full", vision._normalize), ("gray", grayscale_only)):
                with patch.object(vision, "_normalize", fn):
                    analysis = vision.analyze(frame, method="otsu", ink="auto")
                text = reader.predict(analysis.symbols, "cnn")
                counts[f"{kind}_{mode}"] += int(text == truth)
                rows.append(dict(file=name, condition=kind, preprocessing=mode,
                                 truth=truth, prediction=text, boxes=len(analysis.boxes),
                                 exact=int(text == truth)))
    write_csv(RESULTS / "ablation.csv", rows)
    return dict(counts)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    study = paired_results()
    study["macro_f1"] = class_metrics()
    study["ablation_exact"] = ablation()
    report = json.dumps(study, indent=2)
    print(report)
    (RESULTS / "study.json").write_text(report, encoding="utf-8")
