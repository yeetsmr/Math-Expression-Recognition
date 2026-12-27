"""Audit the shipped models, splits and synthetic benchmark from the project root.

Run after installing requirements-train.txt. Outputs a separate audit JSON.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np

from benchmark import compose, expression
from dataset import LATEX, download_data, prepare
from make_examples import scene
from recognition import LABELS, MODEL_DIR, Recognizer
from train import build_training_set


def counts(values):
    return dict(sorted(Counter(map(str, values)).items()))


def writer_counts(sets):
    a, b = sets
    return dict(train=len(a), test=len(b), shared=len(a & b))


def audit_archives(data):
    hasy_users = [set(), set()]
    with ZipFile(data / "hasy.zip") as archive:
        for split, name in enumerate(("train", "test")):
            with archive.open(f"classification-task/fold-1/{name}.csv") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                    label = LATEX.get(row["latex"], row["latex"])
                    if label in LABELS and row["user_id"]:
                        hasy_users[split].add(row["user_id"])

    writers = [set(), set()]
    files = [Counter(), Counter()]
    with ZipFile(data / "crohme.zip") as archive:
        for name in archive.namelist():
            if not name.startswith("TrainINKML_2013/TrainINKML/") or not name.lower().endswith(".inkml"):
                continue
            split = int(int(hashlib.sha256(name.encode()).hexdigest(), 16) % 10 == 0)
            files[split]["considered"] += 1
            try:
                root = ET.fromstring(archive.read(name))
            except ET.ParseError:
                files[split]["parse_errors"] += 1
                continue
            files[split]["valid"] += 1
            labels = [g.findtext("{*}annotation", "").strip() for g in root.findall(".//{*}traceGroup")]
            if any(LATEX.get(label, label) in LABELS for label in labels):
                files[split]["target_bearing"] += 1
                for tag in root.findall("{*}annotation"):
                    if tag.get("type") == "writer" and tag.text:
                        writers[split].add(tag.text)
    return {
        "crohme_files": dict(train=files[0], test=files[1]),
        "hasy_user_ids": writer_counts(hasy_users),
        "crohme_writer_strings": writer_counts(writers),
        "scope": "Target-bearing records in source splits before balancing. IDs are source metadata, not verified identities.",
    }


class TrackedOrder:
    """Observe which source rows the actual class-balancing function shuffles."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.orders = []

    def permutation(self, rows):
        order = self.rng.permutation(rows)
        self.orders.append(order)
        return order

    def __getattr__(self, name):
        return getattr(self.rng, name)


def audit_fitted(x, y, source, metadata):
    n = metadata["per_class"]
    rng = TrackedOrder(metadata["seed"])
    fitted, _ = build_training_set(x, y, n, rng)
    used = np.concatenate([np.resize(order, n) for order in rng.orders])
    unchanged = sum(min(len(order), n // 2) for order in rng.orders)
    rasters = {a.tobytes() for a in fitted}
    return dict(
        examples=len(fitted), distinct_source_records=len(np.unique(used)),
        by_source=counts(source[used]), unmodified=unchanged,
        augmented=len(fitted) - unchanged, distinct_rasters=len(rasters),
    ), rasters


def audit_test(x, y, fitted_rasters):
    overlap = np.array([a.tobytes() in fitted_rasters for a in x])
    output = {
        "matching_test_rasters": int(overlap.sum()),
        "matching_labels": counts(LABELS[i] for i in y[overlap]),
        "comparison": "Exact byte equality of normalized uint8 arrays versus the actual 48k training input tensor.",
    }
    reader = Recognizer()
    for method in ("cnn", "svm"):
        predictions = "".join(reader.predict(x[i:i + 128], method) for i in range(0, len(x), 128))
        correct = np.array([LABELS.index(p) for p in predictions]) == y
        output[method] = dict(
            correct=int(correct.sum()), correct_on_matches=int(correct[overlap].sum()),
            correct_excluding_matches=int(correct[~overlap].sum()),
            total_excluding_matches=int((~overlap).sum()),
            accuracy_excluding_matches=float(correct[~overlap].mean()),
        )
    return output


def audit_benchmark(x, y, source, test, fitted_rasters):
    rng = np.random.default_rng(76001)
    pools = {}
    for i, label in enumerate(LABELS):
        rows = np.flatnonzero(test & (y == i) & (source != "mnist"))
        pools[label] = list(rng.permutation(rows))
    used = []
    exact = 0
    directory = MODEL_DIR.parent / "benchmark"
    with (directory / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    for i, row in enumerate(manifest):
        truth = expression(i, rng)
        if truth != row["expression"]:
            raise ValueError(f"Unexpected label at {row['file']}")
        pieces = {key: [] for key in LABELS}
        for key in truth:
            index = pools[key].pop()
            used.append(index)
            pieces[key].insert(0, x[index])
        line = compose(truth, pieces, rng)
        style = ("page", "plain", "grid")[(i + i // 6) % 3]
        paper = scene(line, style, rng)
        encoded = cv2.imencode(".jpg", paper, [cv2.IMWRITE_JPEG_QUALITY, 89])[1].tobytes()
        exact += int(encoded == (directory / row["file"]).read_bytes())
    return dict(
        images=len(manifest), identical_jpegs=exact, symbol_records=len(used),
        distinct_symbol_records=len(set(used)), by_source=counts(source[used]),
        matching_fitted_rasters=sum(a.tobytes() in fitted_rasters for a in x[used]),
        note="JPEG byte identity can depend on the codec version. The same 60 rows are reused across perturbations.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("audit_data.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    download_data(args.data)
    x, y, source, test = prepare(args.data)
    metadata = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    report = {"class_order": LABELS, "archives": audit_archives(args.data)}
    for label, mask in (("training_pool", ~test), ("held_out", test)):
        report[label] = dict(
            records=int(mask.sum()), by_source=counts(source[mask]),
            by_label=np.bincount(y[mask], minlength=len(LABELS)).tolist(),
        )
    report["fitted"], rasters = audit_fitted(x[~test], y[~test], source[~test], metadata)
    report["sensitivity"] = audit_test(x[test], y[test], rasters)
    report["benchmark"] = audit_benchmark(x, y, source, test, rasters)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
