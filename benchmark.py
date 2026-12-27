"""Sınıflandırıcıya gösterilmemiş el yazılarını 60 yeni işlem satırında birleştir."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from dataset import prepare
from make_examples import crop, scene
from recognition import LABELS


def expression(index, rng):
    a, b, c = rng.integers(1, 10, 3)
    n = rng.integers(10, 100)
    patterns = [f"{n}+{b}×{c}", f"({a}+{b})×{c}", f"{n}-{a}+{c}",
                f"{a * b}÷{b}+{c}", f"{a}×({b}-{c})", f"{n}+{a}-{b}"]
    return patterns[index % len(patterns)]


def compose(text, pools, rng):
    pieces = []
    for token in text:
        mask = crop(pools[token].pop())
        h, w = mask.shape
        extent = rng.integers(48, 69) if token.isdigit() or token in "()" else rng.integers(35, 50)
        scale = extent / max(w, h)
        piece = cv2.resize(mask, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_CUBIC)
        pieces.append(piece)
    gap = int(rng.integers(5, 17))
    width = sum(piece.shape[1] for piece in pieces) + gap * (len(text) - 1)
    line = np.zeros((96, width), np.uint8)
    x = 0
    for piece in pieces:
        h, w = piece.shape
        y = (96 - h) // 2 + int(rng.integers(-5, 6))
        line[y:y + h, x:x + w] = piece
        x += w + gap
    return line


def generate(data, out):
    rng = np.random.default_rng(76001)
    images, labels, sources, test = prepare(data)
    pools = {}
    for index, token in enumerate(LABELS):
        mask = test & (labels == index) & (sources != "mnist")
        pools[token] = list(rng.permutation(images[mask]))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file", "expression", "condition"))
        for i in range(60):
            truth = expression(i, rng)
            line = compose(truth, pools, rng)
            style = ("page", "plain", "grid")[(i + i // 6) % 3]
            paper = scene(line, style, rng)
            name = f"test_{i + 1:02}.jpg"
            cv2.imencode(".jpg", paper, [cv2.IMWRITE_JPEG_QUALITY, 89])[1].tofile(out / name)
            writer.writerow((name, truth, "clean"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("benchmark"))
    args = parser.parse_args()
    generate(args.data, args.out)
