from fractions import Fraction
from pathlib import Path
import unittest

from arithmetic import evaluate
from main import decode
from recognition import Recognizer
from vision import analyze

ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_math(self):
        for expr, expected in {
            "12+3×4": 24, "(12+3)×4": 60, "4×−2+1": -7,
            "12÷3÷2": 2, "1÷3+1÷6": Fraction(1, 2), "007 + 1": 8,
            "1--2": 3, "2x(4-1)": 6,
        }.items():
            self.assertEqual(evaluate(expr), expected)
        for text in ("", "(12+3", "2**4", "12 34", "3a", "4//2", "2(3)", "2÷0", "2" * 130):
            with self.assertRaises(ValueError):
                evaluate(text)

    def test_model_comparison(self):
        image = decode((ROOT / "benchmark/test_27.jpg").read_bytes())
        symbols = analyze(image, "sauvola", "auto").symbols
        reader = Recognizer()
        cnn = reader.predict(symbols, "cnn")
        svm = reader.predict(symbols, "svm")
        self.assertEqual((cnn, svm), ("66-1+4", "66-1÷4"))
        self.assertEqual(evaluate(cnn), 69)
        self.assertEqual(evaluate(svm), Fraction(263, 4))

    def test_bundled_models(self):
        reader = Recognizer()
        image = decode((ROOT / "examples/kareli.jpg").read_bytes())
        for method in ("otsu", "sauvola", "gaussian"):
            symbols = analyze(image, method).symbols
            self.assertEqual(len(symbols), 6)
            for model in ("cnn", "svm"):
                self.assertEqual(reader.predict(symbols, model), "12+3×4")
                self.assertEqual(reader.predict([], model), "")


if __name__ == "__main__":
    unittest.main()
