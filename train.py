"""MNIST, HASYv2 ve CROHME üzerinde iki modeli eğit ve dışa aktar."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from sklearn.svm import LinearSVC
import torch
from torch import nn

from dataset import prepare
from recognition import LABELS, MODEL_DIR, Recognizer, hog_features


def augment(image, rng):
    angle = rng.uniform(-12, 12)
    matrix = cv2.getRotationMatrix2D((13.5, 13.5), angle, rng.uniform(0.88, 1.1))
    shear = rng.uniform(-0.15, 0.15)
    matrix[0, 1] += shear
    matrix[0, 2] -= 13.5 * shear
    matrix[:, 2] += rng.uniform(-1, 1, size=2)
    result = cv2.warpAffine(image, matrix, (28, 28))
    effect = rng.random()
    if effect < 0.20:
        result = cv2.dilate(result, np.ones((2, 2), np.uint8))
    elif effect < 0.40:
        result = cv2.GaussianBlur(result, (3, 3), 0.65)
    elif effect < 0.65:
        result = cv2.threshold(result, 90, 255, cv2.THRESH_BINARY)[1]
    return result


def build_training_set(x, y, per_class, rng):
    # Keep rare classes balanced. Extra samples receive a fresh transformation.
    training, labels = [], []
    for i in range(len(LABELS)):
        available = rng.permutation(np.flatnonzero(y == i))
        if not len(available):
            raise ValueError(f"Eğitim örneği eksik: {LABELS[i]}")
        for j in range(per_class):
            image = x[available[j % len(available)]]
            if j >= len(available) or j >= per_class // 2:
                image = augment(image, rng)
            training.append(image)
            labels.append(i)
    return np.stack(training), np.asarray(labels, np.int64)


def fit_cnn(x, y, epochs, directory):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"CNN • {device}", flush=True)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 40, 3, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(40 * 7 * 7, 80), nn.ReLU(), nn.Dropout(0.25),
        nn.Linear(80, len(LABELS)),
    ).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.CrossEntropyLoss()
    images = torch.from_numpy(x).unsqueeze(1).to(device, dtype=torch.float32) / 255
    targets = torch.from_numpy(y).to(device)
    for epoch in range(epochs):
        total = 0
        for batch in torch.randperm(len(x), device=device).split(192):
            optimizer.zero_grad(set_to_none=True)
            logits = net(images[batch])
            loss = loss_fn(logits, targets[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        schedule.step()
        print(f"Tur {epoch + 1}/{epochs} • eğitim kaybı {total / len(x):.4f}", flush=True)
    net.cpu().eval()
    torch.onnx.export(
        net, torch.zeros(1, 1, 28, 28), str(directory / "cnn.onnx"),
        input_names=["images"], output_names=["scores"], opset_version=13,
        dynamic_axes={"images": {0: "batch"}, "scores": {0: "batch"}}, dynamo=False,
    )


def fit_svm(x, y, directory):
    print("HOG + doğrusal SVM", flush=True)
    classifier = LinearSVC(C=0.3, dual=False, tol=0.001, random_state=42)
    classifier.fit(hog_features(x), y)
    np.savez_compressed(directory / "svm.npz", labels=LABELS,
                        weights=classifier.coef_.astype(np.float32),
                        bias=classifier.intercept_.astype(np.float32))


def test_export(directory, x, y, sources):
    reader = Recognizer(directory)
    results = {}
    for model in ("cnn", "svm"):
        predictions = "".join(reader.predict(x[i:i + 128], model) for i in range(0, len(x), 128))
        predicted = np.array([LABELS.index(p) for p in predictions])
        matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
        np.add.at(matrix, (y, predicted), 1)
        with (directory / f"{model}_confusion.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["gerçek / tahmin", *LABELS])
            for label, row in zip(LABELS, matrix):
                writer.writerow([label, *row])
        results[model] = {}
        for name in ["all", *np.unique(sources)]:
            subset = np.ones(len(y), bool) if name == "all" else sources == name
            results[model][name] = {
                "samples": int(subset.sum()),
                "accuracy": float(np.mean(y[subset] == predicted[subset])),
            }
        print(model, results[model], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.per_class < 2:
        parser.error("--epochs en az 1, --per-class en az 2 olmalı.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    images, labels, sources, test = prepare(args.data)
    x, y = build_training_set(images[~test], labels[~test], args.per_class, rng)
    print(f"{len(x)} eğitim / {test.sum()} ayrılmış test sembolü", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        directory = Path(tmp)
        fit_cnn(x, y, args.epochs, directory)
        fit_svm(x, y, directory)
        results = test_export(directory, images[test], labels[test], sources[test])
        metadata = dict(labels=LABELS, seed=args.seed, epochs=args.epochs,
                        per_class=args.per_class, isolated_symbols=results)
        (directory / "metrics.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        for file in directory.iterdir():
            file.replace(args.out / file.name)


if __name__ == "__main__":
    main()
