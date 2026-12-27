"""İndirilen veri dosyalarını doğrula ve yayımlanmış eğitim/test ayrımlarını oku."""

import csv
import hashlib
import io
from pathlib import Path
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np

from recognition import LABELS
from vision import normalize_symbol

SOURCES = {
    "mnist.npz": (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
    ),
    "hasy.zip": (
        "https://www.kaggle.com/api/v1/datasets/download/guru001/hasyv2",
        "67e2571c2d533ed67361935d93cdbe26ceb44b2f22c7d90a88e0074f242219e4",
    ),
    "crohme.zip": (
        "https://www.kaggle.com/api/v1/datasets/download/rtatman/handwritten-mathematical-expressions",
        "e4474cabb6a1096e694f89a9bcc780e93bce852656fe96eda255c1c98f583e26",
    ),
}
LATEX = {r"\times": "×", r"\div": "÷", r"\left(": "(", r"\right)": ")"}


def download_data(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in SOURCES.items():
        dest = directory / name
        candidate = dest if dest.exists() else dest.with_suffix(".part")
        if candidate != dest:
            print(f"İndiriliyor: {url}", flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, candidate.open("wb") as out:
                shutil.copyfileobj(response, out)
        with candidate.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != checksum:
            raise ValueError(f"{name} SHA-256 doğrulaması başarısız. Kaynağı kontrol edin: {url}")
        if candidate != dest:
            candidate.replace(dest)


def mnist(directory):
    with np.load(directory / "mnist.npz") as source:
        for split in ("train", "test"):
            for label, image in zip(source["y_" + split], source["x_" + split]):
                yield split, str(label), normalize_symbol(cv2.threshold(image, 90, 255, 0)[1])


def hasy(directory):
    with ZipFile(directory / "hasy.zip") as archive:
        for split in ("train", "test"):
            filename = f"classification-task/fold-1/{split}.csv"
            with archive.open(filename) as file:
                for row in csv.DictReader(io.TextIOWrapper(file, encoding="utf-8")):
                    label = LATEX.get(row["latex"], row["latex"])
                    if label not in LABELS:
                        continue
                    path = "hasy-data/" + Path(row["path"]).name
                    data = np.frombuffer(archive.read(path), dtype=np.uint8)
                    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                    yield split, label, normalize_symbol(255 - image)


def render_strokes(strokes):
    points = np.vstack(strokes)
    origin = points.min(axis=0)
    extent = max(np.ptp(points, axis=0))
    if extent <= 0:
        return None
    image = np.zeros((64, 64), np.uint8)
    for stroke in strokes:
        path = np.rint((stroke - origin) * (52 / extent) + 6).astype(np.int32)
        cv2.polylines(image, [path], False, 255, 4, cv2.LINE_AA)
        cv2.circle(image, tuple(path[0]), 2, 255, -1)
    return normalize_symbol(image)


def crohme(directory):
    # The mirror includes duplicate, flattened copies. Use nested 2013 files only.
    # Official test files in this archive lack segmentation labels. Keep 10%
    # of annotated expressions together as a local held-out split.
    with ZipFile(directory / "crohme.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("TrainINKML_2013/TrainINKML/") or not name.lower().endswith(".inkml"):
                continue
            bucket = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 10
            split = "test" if bucket == 0 else "train"
            try:
                root = ET.fromstring(archive.read(name))
            except ET.ParseError:
                print(f"Bozuk InkML atlandı: {name}")
                continue
            traces = {t.get("id"): t.text for t in root.findall("{*}trace")}
            for group in root.findall(".//{*}traceGroup"):
                text = group.findtext("{*}annotation", "").strip()
                label = LATEX.get(text, text)
                if label not in LABELS:
                    continue
                strokes = []
                for view in group.findall("{*}traceView"):
                    values = traces[view.attrib["traceDataRef"]]
                    points = [p.split()[:2] for p in values.split(",") if p.strip()]
                    if points:
                        strokes.append(np.asarray(points, dtype=np.float32))
                if strokes:
                    image = render_strokes(strokes)
                    if image is not None:
                        yield split, label, image


def prepare(directory):
    directory = Path(directory)
    cache = directory / "symbols_v2.npz"
    if not cache.exists():
        download_data(directory)
        images, targets, sources, testing = [], [], [], []
        for loader in (mnist, hasy, crohme):
            print(loader.__name__, flush=True)
            for split, label, image in loader(directory):
                if image.any():
                    images.append(image)
                    targets.append(LABELS.index(label))
                    sources.append(loader.__name__)
                    testing.append(split == "test")
        temp = directory / "symbols_v2.tmp.npz"
        np.savez_compressed(temp, x=images, y=targets, source=sources, test=testing)
        temp.replace(cache)
    with np.load(cache, allow_pickle=False) as data:
        return data["x"], data["y"], data["source"], data["test"]
