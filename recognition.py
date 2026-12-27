"""16 sınıflı tanıma. Eğitim kitaplıklarına ihtiyaç duymadan iki modeli çalıştırır."""

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

LABELS = tuple("0123456789+-×÷()")
MODEL_DIR = Path(__file__).resolve().parent / "models"


def hog_features(symbols):
    descriptor = cv2.HOGDescriptor((28, 28), (14, 14), (7, 7), (7, 7), 9)
    return np.stack([descriptor.compute(s).ravel() for s in symbols])


class Recognizer:
    def __init__(self, directory=MODEL_DIR):
        directory = Path(directory)
        # Read bytes first for compatibility with non-ASCII Windows paths.
        data = np.frombuffer((directory / "cnn.onnx").read_bytes(), np.uint8)
        self.net = cv2.dnn.readNetFromONNX(data)
        self.lock = Lock()
        with np.load(directory / "svm.npz", allow_pickle=False) as model:
            self.weights = model["weights"]
            self.bias = model["bias"]
            if tuple(model["labels"]) != LABELS:
                raise ValueError("Model class order mismatch.")

    def predict(self, symbols, model="cnn"):
        if not len(symbols):
            return ""
        if model == "cnn":
            batch = np.asarray(symbols, np.float32)[:, None, :, :] / 255
            # Streamlit can serve several sessions using the same network.
            with self.lock:
                self.net.setInput(batch)
                scores = self.net.forward().copy()
        elif model == "svm":
            scores = hog_features(symbols) @ self.weights.T + self.bias
        else:
            raise ValueError("Expected a CNN or SVM model.")
        return "".join(LABELS[i] for i in scores.argmax(axis=1))
