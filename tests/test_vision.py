import unittest

import cv2
import numpy as np

from vision import analyze, normalize_symbol, segment


class VisionTests(unittest.TestCase):
    def test_grid_and_clipped_page(self):
        photo = np.full((640, 500, 3), (208, 216, 218), np.uint8)
        photo[:110] = (45, 36, 17)
        for x in range(8, 500, 30):
            cv2.line(photo, (x, 140), (x, 639), (150, 150, 150), 1)
        for y in range(140, 640, 30):
            cv2.line(photo, (8, y), (499, y), (150, 150, 150), 1)
        for color in ((105, 39, 31), (24, 24, 24)):
            frame = photo.copy()
            cv2.putText(frame, "12+3x4", (110, 260), cv2.FONT_HERSHEY_SIMPLEX,
                        1.6, color, 3, cv2.LINE_AA)
            for method in ("otsu", "sauvola", "gaussian"):
                with self.subTest(method=method, color=color):
                    result = analyze(frame, method)
                    self.assertFalse(result.rectified)
                    self.assertEqual(len(result.boxes), 6)
                    self.assertEqual(sorted(result.boxes), result.boxes)
                    self.assertTrue(all(s.shape == (28, 28) for s in result.symbols))

    def test_perspective_and_shadow(self):
        page = np.full((430, 560, 3), 230, np.uint8)
        cv2.putText(page, "25-3", (155, 225), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
        shade = np.clip(np.linspace(0.1, 1.5, 560), 0.48, 1.0)
        page = (page * shade[None, :, None]).astype(np.uint8)
        self.assertEqual(len(analyze(page).boxes), 4)
        source = np.float32([[0, 0], [559, 0], [559, 429], [0, 429]])
        target = np.float32([[111, 95], [655, 66], [690, 561], [83, 519]])
        transform = cv2.getPerspectiveTransform(source, target)
        photo = cv2.warpPerspective(page, transform, (780, 610), borderValue=(22, 32, 30))
        result = analyze(photo)
        self.assertTrue(result.rectified)
        self.assertEqual(len(result.boxes), 4)

    def test_division_and_touching(self):
        mask = np.zeros((150, 280), np.uint8)
        for x in (35, 63, 200):
            cv2.ellipse(mask, (x, 75), (8, 16), 0, 0, 360, 255, 3)
        cv2.line(mask, (43, 75), (55, 75), 255, 1)
        cv2.line(mask, (105, 75), (145, 75), 255, 3)
        for y in (60, 90):
            cv2.circle(mask, (125, y), 3, 255, -1)
        _, boxes = segment(mask)
        self.assertEqual(len(boxes), 4)
        self.assertGreaterEqual(boxes[2][3], 35)

    def test_blank_and_normalization(self):
        self.assertEqual(analyze(np.full((250, 500, 3), 255, np.uint8)).boxes, [])
        mask = np.zeros((40, 60), np.uint8)
        mask[12:32, 25:30] = 255
        symbol = normalize_symbol(mask)
        self.assertEqual(cv2.boundingRect(symbol), (11, 4, 5, 20))


if __name__ == "__main__":
    unittest.main()
