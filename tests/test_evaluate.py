import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import evaluate


class EvaluationTests(unittest.TestCase):
    def test_gaps_do_not_shift_remaining_symbols(self):
        self.assertEqual(evaluate.align("12+3", "1+3"),
                         [("1", "1"), ("2", "∅"), ("+", "+"), ("3", "3")])
        self.assertEqual(evaluate.align("1+3", "12+3")[1], ("∅", "2"))
        self.assertEqual(evaluate.canonical(" 7 x 4 − 2 / 1 "), "7×4-2÷1")

    def test_empty_prediction_and_extra_symbols(self):
        records = [dict(source="manifest", condition="clean", method="otsu", model="cnn",
                        truth=truth, prediction=pred, exact=int(truth == pred))
                   for truth, pred in [("3", "3"), ("23", ""), ("5", "65"), ("4", "0")]]
        rows, matrices = evaluate.summarize(records)
        self.assertEqual(len(rows), 1)
        metrics = rows[0]
        self.assertEqual(metrics["symbol_accuracy"], 2 / 6)
        self.assertEqual(metrics["cer"], 4 / 5)
        self.assertEqual(metrics["expression_accuracy"], 1 / 4)
        self.assertEqual(sum(next(iter(matrices.values())).values()), 6)

    def test_reproducible_perturbations(self):
        image = np.full((100, 130, 3), 180, np.uint8)
        first = dict(evaluate.variants(image, "clean", True, 88))
        second = dict(evaluate.variants(image, "clean", True, 88))
        self.assertEqual(set(first), {"clean", "shadow", "blur", "rotation", "noise"})
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        self.assertEqual(len(list(evaluate.variants(image, "blur", True, 88))), 1)

    def test_report_includes_all_methods_and_failures(self):
        recognizer = SimpleNamespace(LABELS=tuple("0123456789+-×÷()"),
                                     Recognizer=lambda: SimpleNamespace(predict=lambda *_: "3"))
        vision = SimpleNamespace(analyze=lambda *a, **kw: SimpleNamespace(symbols=[]))
        with TemporaryDirectory() as folder, patch.dict(sys.modules, recognition=recognizer, vision=vision):
            root = Path(folder)
            manifest = root / "test.csv"
            manifest.write_text("file,expression,condition\nsample_α.png,3+4,clean\n", encoding="utf-8")
            image = np.full((100, 130, 3), 180, np.uint8)
            (root / "sample_α.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
            args = ["evaluate.py", str(manifest), "--out", folder, "--augment", "--synthetic"]
            with patch.object(sys, "argv", args):
                evaluate.main()
            html = (root / "report.html").read_text(encoding="utf-8")
            self.assertIn('lang="en"', html)
            self.assertIn("Synthetic images", html)
            self.assertIn("Confusion matrices", html)
            self.assertIn("Adaptive Gaussian", html)
            self.assertIn("Incorrect predictions (30)", html)
            with (root / "summary.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 30)
            self.assertTrue(all(row["deletions"] == "3" for row in rows))


if __name__ == "__main__":
    unittest.main()
