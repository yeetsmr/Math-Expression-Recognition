"""Launch the app or process a photo in the terminal."""

import argparse
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from arithmetic import evaluate
from recognition import Recognizer
from vision import analyze

ROOT = Path(__file__).resolve().parent


def decode(data):
    if not data:
        raise ValueError("Empty file.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unreadable image file.")
    return image


def zoom_line(frame, boxes):
    if not boxes:
        return frame
    x, y, w, h = cv2.boundingRect(np.array(
        [(x, y) for x, y, _, _ in boxes] + [(x + w, y + h) for x, y, w, h in boxes],
        dtype=np.int32))
    margin = max(8, int(h * 0.32))
    return frame[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", nargs="?", type=Path)
    parser.add_argument("--method", choices=["otsu", "gaussian", "sauvola"], default="otsu")
    parser.add_argument("--ink", choices=["auto", "blue", "dark"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("cikti"))
    args = parser.parse_args()
    if not args.photo:
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"], cwd=ROOT)
    try:
        image = decode(args.photo.read_bytes())
        result = analyze(image, args.method, args.ink)
        reader = Recognizer()
        args.out.mkdir(parents=True, exist_ok=True)
        for name in ("paper", "normalized", "mask", "overlay"):
            cv2.imencode(".png", getattr(result, name))[1].tofile(args.out / f"{name}.png")
        if not result.symbols:
            parser.error("No symbols detected.")
        for model in ("cnn", "svm"):
            text = reader.predict(result.symbols, model)
            try:
                answer = evaluate(text)
            except ValueError as exc:
                answer = str(exc)
            print(f"{model.upper()}  {text} = {answer}")
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
