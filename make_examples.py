"""Generate synthetic scenes from MNIST test digits and drawn arithmetic marks.

Rebuild with python make_examples.py --data ../data. Keeps real photos separate.
The first image is an illustrative case with manually selected legible digits.
The remaining scenes sample held-out digits without replacement, using a seed.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


EXAMPLES = [
    ("kareli.jpg", "12+3×4", "grid"),
    ("duz.jpg", "80÷4-2", "plain"),
    ("sayfa.jpg", "(6+7)×2", "page"),
    ("islem04.jpg", "25-9+7", "grid"),
    ("islem05.jpg", "36÷(3+3)", "plain"),
    ("islem06.jpg", "17+4×8", "page"),
    ("islem07.jpg", "9×(12-5)", "plain"),
    ("islem08.jpg", "43+21", "grid"),
    ("islem09.jpg", "50÷2+6", "page"),
    ("islem10.jpg", "(8-3)×7", "grid"),
    ("islem11.jpg", "64÷8+3", "plain"),
    ("islem12.jpg", "100-26", "page"),
]
DEMO_DIGITS = {"1": 2, "2": 1, "3": 30, "4": 4}


def draw_operator(mark, rng):
    """Draw the pen strokes on a square, letting crop() strip the margins."""
    canvas = np.zeros((80, 80), np.uint8)
    pen = int(rng.integers(4, 7))

    def stroke(start, end):
        cv2.line(canvas, start, end, 255, pen, cv2.LINE_AA)

    if mark in ("+", "-", "÷"):
        stroke((20, 41), (60, 39))
        if mark == "+":
            stroke((39, 21), (41, 59))
        if mark == "÷":
            for y in (25, 55):
                cv2.circle(canvas, (40, y), 4, 255, -1, cv2.LINE_AA)
    elif mark == "×":
        stroke((24, 25), (56, 55))
        stroke((55, 23), (25, 56))
    else:
        start = 110 if mark == "(" else -70
        cv2.ellipse(canvas, (40, 40), (24, 34), 0, start, start + 140, 255, pen, cv2.LINE_AA)
    return canvas


def crop(canvas):
    x, y, width, height = cv2.boundingRect((canvas > 40).astype(np.uint8))
    return canvas[y:y + height, x:x + width]


def compose_line(expression, digits, rng, demo):
    glyphs = []
    for mark in expression:
        if mark.isdigit():
            digit = digits[mark].pop()
            digit = crop(digit)
            height = int(rng.integers(49, 57))
            width = max(5, round(height * digit.shape[1] / digit.shape[0]))
            glyph = cv2.resize(digit, (width, height), interpolation=cv2.INTER_CUBIC)
            # Sharpen the interpolated edge to resemble pen strokes.
            glyph = np.clip(2 * glyph.astype(np.int16) - 120, 0, 255).astype(np.uint8)
        else:
            glyph = crop(draw_operator(mark, rng))
        glyphs.append(glyph)

    gap = 10 if demo else int(rng.integers(10, 19))
    full_width = sum(g.shape[1] for g in glyphs) + gap * (len(glyphs) - 1)
    line = np.zeros((92, full_width), np.uint8)
    x = 0
    for glyph in glyphs:
        h, w = glyph.shape
        y = (len(line) - h) // 2 + int(rng.integers(-3, 4))
        line[y:y + h, x:x + w] = glyph
        x += w + gap
    return line


def scene(line, style, rng):
    grid = style == "grid"
    height, width = (1024, 768) if grid else (440, 800)
    page = np.full((height, width, 3), (229, 238, 242), np.uint8)
    if grid:
        for x in range(24, width, 53):
            cv2.line(page, (x, 300), (x, height), (181, 184, 186), 1, cv2.LINE_AA)
        for y in range(300, height, 53):
            cv2.line(page, (24, y), (width, y), (181, 184, 186), 1, cv2.LINE_AA)
        cv2.fillConvexPoly(page, np.array([[0, 0], [0, 193], [width, 179], [width, 0]]),
                           (31, 42, 66), cv2.LINE_AA)

    h, w = line.shape
    y = (410 if grid else 220) - h // 2
    x = (width - w) // 2 + int(rng.integers(-45, 45))
    alpha = line[..., None] / 255.0
    color = np.array([97, 42, 38] if grid else [41, 38, 37])
    patch = page[y:y + h, x:x + w]
    patch[:] = patch * (1 - alpha) + color * alpha

    if style == "page":
        src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        dst = np.float32([[65, 31], [864, 56], [881, 484], [34, 501]])
        dst += rng.uniform(-14, 14, size=(4, 2)).astype(np.float32)
        page = cv2.warpPerspective(page, cv2.getPerspectiveTransform(src, dst),
                                   (920, 540), borderValue=(58, 72, 86))
    return cv2.GaussianBlur(page, (3, 3), 0.55)


def generate(data, output, seed):
    rng = np.random.default_rng(seed)
    with np.load(data / "mnist.npz", allow_pickle=False) as dataset:
        x, y = dataset["x_test"], dataset["y_test"]
    demo = {digit: [x[index]] for digit, index in DEMO_DIGITS.items()}
    digits = {}
    for n in range(10):
        indices = np.flatnonzero(y == n)
        indices = np.setdiff1d(indices, list(DEMO_DIGITS.values()))
        digits[str(n)] = list(x[rng.permutation(indices)])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("file", "expression", "condition"))
        for index, (filename, expression, style) in enumerate(EXAMPLES):
            line = compose_line(expression, demo if index == 0 else digits, rng, index == 0)
            photo = scene(line, style, rng)
            ok, encoded = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 91])
            if not ok:
                raise OSError(filename)
            (output / filename).write_bytes(encoded.tobytes())
            writer.writerow((filename, expression, "clean"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing mnist.npz")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "examples")
    parser.add_argument("--seed", type=int, default=2718)
    options = parser.parse_args()
    generate(options.data, options.out, options.seed)
