"""Tek satırlık el yazısı için sayfa düzeltme, eşikleme ve sembol ayırma."""

from dataclasses import dataclass

import cv2
import numpy as np


Box = tuple[int, int, int, int]


@dataclass
class Analysis:
    paper: np.ndarray
    normalized: np.ndarray
    mask: np.ndarray
    boxes: list[Box]
    symbols: list[np.ndarray]
    rectified: bool
    overlay: np.ndarray


def normalize_symbol(mask: np.ndarray) -> np.ndarray:
    """Açık renkli mürekkebi kırpıp 28×28 siyah zemin üzerinde ortala."""
    result = np.zeros((28, 28), np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return result
    scale = 20 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    symbol = cv2.resize(mask[y:y + h, x:x + w], (width, height),
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left, top = (28 - width) // 2, (28 - height) // 2
    result[top:top + height, left:left + width] = symbol
    return result


def _paper(image):
    h, w = image.shape[:2]
    scale = min(1, 960 / max(h, w))
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 35, 105)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < gray.size * 0.20:
            break
        quad = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        x, y, width, height = cv2.boundingRect(quad)
        if min(x, y, gray.shape[1] - x - width, gray.shape[0] - y - height) < 2:
            continue
        inside = cv2.fillConvexPoly(np.zeros_like(gray), quad, 255)
        kernel = np.ones((13, 13), np.uint8)
        inner = cv2.subtract(inside, cv2.erode(inside, kernel))
        outer = cv2.subtract(cv2.dilate(inside, kernel), inside)
        if np.median(gray[inner > 0]) - np.median(gray[outer > 0]) < 14:
            continue

        corners = quad.reshape(4, 2).astype(np.float32) / scale
        corners = np.roll(corners, -np.argmin(corners.sum(axis=1)), axis=0)
        if corners[1, 0] < corners[-1, 0]:
            corners = corners[[0, 3, 2, 1]]
        sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
        width, height = np.maximum(sides[:2], sides[2:]).round().astype(int)
        target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        transform = cv2.getPerspectiveTransform(corners, target)
        paper = cv2.warpPerspective(image, transform, (int(width), int(height)))
        return paper, True

    # Kısmen görünen sayfada koyu masayı ele. Perspektif için köşe uydurma.
    smooth = cv2.blur(gray, (17, 17))
    level, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    margin = int(min(88, level, np.percentile(smooth, 85) * 0.4))
    bright = cv2.compare(smooth, margin, cv2.CMP_GT)
    outlines, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if outlines:
        outline = max(outlines, key=cv2.contourArea)
        fraction = cv2.contourArea(outline) / gray.size
        if 0.25 < fraction < 0.96 and np.mean(smooth < margin) > 0.04:
            page = cv2.drawContours(np.zeros_like(gray), [outline], -1, 255, cv2.FILLED)
            page = cv2.erode(page, np.ones((23, 23), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
            page = cv2.resize(page, (w, h), interpolation=cv2.INTER_NEAREST)
            x, y, width, height = cv2.boundingRect(page)
            if width and height:
                crop = image[y:y + height, x:x + width].copy()
                crop[page[y:y + height, x:x + width] == 0] = 255
                return crop, False
    return image, False


def _suppress_grid(normalized):
    # Birbirine bağlı, sayfaya yayılan gri kareler yazıdan daha açık olabilir.
    candidate = (normalized < 230).astype(np.uint8)
    if candidate.mean() < 0.03:
        return normalized
    height, width = normalized.shape
    stats = cv2.connectedComponentsWithStats(candidate, connectivity=8)[2][1:]
    spans_page = ((stats[:, 2] > 0.45 * width) & (stats[:, 3] > 0.45 * height)
                  & (stats[:, 4] > 0.025 * normalized.size))
    if np.any(spans_page):
        dark, grid = np.percentile(normalized[candidate > 0], [0.25, 25])
        if grid - dark > 30:
            normalized[normalized > dark + 0.72 * (grid - dark)] = 255
    return normalized


def _normalize(paper, ink):
    gray = cv2.GaussianBlur(cv2.cvtColor(paper, cv2.COLOR_BGR2GRAY), (3, 3), 0.7)
    # Geniş bir kapanma, ince çizgileri doldurarak aydınlatmayı tahmin eder.
    k = max(11, int(min(gray.shape) * 0.075) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    background = cv2.blur(background, (k, k))
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    if ink == "dark":
        return _suppress_grid(normalized)
    b, g, r = cv2.split(paper)
    blue = cv2.subtract(b, cv2.addWeighted(g, 0.5, r, 0.5, 0))
    strong = (blue > 14) & (normalized < 175)
    if ink == "blue" or (strong.sum() >= max(16, gray.size * 0.00003)
                         and strong.sum() > 0.27 * (normalized < 150).sum()):
        normalized[(blue < 5) | (normalized > 235)] = 255
        return normalized
    return _suppress_grid(normalized)


def threshold(gray: np.ndarray, method: str) -> np.ndarray:
    """Aynı aydınlatma düzeltmesinden sonra üç alternatif ikilileştirme."""
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    window = max(21, int(min(gray.shape) * 0.06) | 1)
    if method == "gaussian":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, window, 11)
    if method != "sauvola":
        raise ValueError("Expected otsu, gaussian or sauvola thresholding.")
    values = gray.astype(np.float32)
    mean = cv2.blur(values, (window, window))
    square_mean = cv2.blur(values * values, (window, window))
    deviation = np.sqrt(np.maximum(square_mean - mean * mean, 0))
    level = mean * (1 + 0.20 * (deviation / 128 - 1))
    return (values < level).astype(np.uint8) * 255


def _components(mask):
    height, width = mask.shape
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2]
    minimum = max(3, mask.size * 0.000002)
    return [(int(x), int(y), int(w), int(h), int(area)) for x, y, w, h, area in stats[1:]
            if area >= minimum and w < 0.85 * width and h < 0.95 * height
            and x > 0 and y > 0 and x + w < width and y + h < height]


def _deskew(paper, normalized, mask):
    # Farklı büyüklüklerdeki işaretler için uzak merkez çiftlerinin eğimi daha kararlı.
    parts = sorted(_components(mask), key=lambda part: -part[4])[:40]
    if len(parts) < 3:
        return paper, normalized, mask
    typical = np.median([h for _, _, _, h, _ in parts[:8]])
    centers = [(x + w / 2, y + h / 2) for x, y, w, h, _ in parts
               if 0.46 * typical < h < 1.8 * typical]
    slopes = [(v - y) / (u - x) for x, y in centers for u, v in centers
              if u - x > 1.2 * typical and abs(v - y) < 0.6 * (u - x)]
    if len(slopes) < 2:
        return paper, normalized, mask
    slope = np.median(slopes)
    angle = np.degrees(np.arctan(slope))
    if abs(angle) < 1.8 or np.median(np.abs(np.array(slopes) - slope)) > 0.13:
        return paper, normalized, mask
    h, w = mask.shape
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    size = np.ceil(np.abs(transform[:, :2]) @ [w, h]).astype(int)
    transform[:, 2] += (size - [w, h]) / 2
    output = tuple(map(int, size))
    return (
        cv2.warpAffine(paper, transform, output, borderValue=(255, 255, 255)),
        cv2.warpAffine(normalized, transform, output, borderValue=255),
        cv2.warpAffine(mask, transform, output, flags=cv2.INTER_NEAREST),
    )


def _division(parts):
    """Yatay çizginin üstünde ve altında ortalanmış iki noktayı birleştir."""
    remaining = parts.copy()
    merged = []
    for bar in parts:
        x, y, w, h, _ = bar
        if w < 2.4 * h or bar not in remaining:
            continue
        dots = [p for p in remaining if max(p[2:4]) <= 0.48 * w
                and abs(p[0] + p[2] / 2 - x - w / 2) < 0.27 * w]
        above = [p for p in dots if 0 <= y - p[1] - p[3] <= 0.72 * w]
        below = [p for p in dots if 0 <= p[1] - y - h <= 0.72 * w]
        if above and below:
            top = max(above, key=lambda p: p[1])
            bottom = min(below, key=lambda p: p[1])
            for part in (top, bar, bottom):
                remaining.remove(part)
            merged.append((x, top[1], w, bottom[1] + bottom[3] - top[1],
                           bar[4] + top[4] + bottom[4]))
    return remaining + merged


def _split(mask, box, typical_width, depth=0):
    x, y, w, h = box
    if depth >= 3 or w < max(1.52 * typical_width, 1.05 * h, 8) or w > h * 4:
        return [box]
    crop = mask[y:y + h, x:x + w]
    profile = np.count_nonzero(crop, axis=0)
    left, right = round(0.22 * w), round(0.78 * w)
    # Eşit derinlikteki vadilerde merkeze en yakın sütunu seç.
    indices = np.arange(left, right)
    cut = int(indices[np.argmin(profile[indices] + np.abs(indices / w - 0.5))])
    if profile[cut] > 0.32 * min(profile[:cut].max(), profile[cut:].max()):
        return [box]
    parts = []
    for start, stop in ((0, cut), (cut, w)):
        px, py, pw, ph = cv2.boundingRect(crop[:, start:stop])
        if ph < 0.55 * h or pw < 0.12 * h:
            return [box]
        parts.extend(_split(mask, (x + px + start, y + py, pw, ph), typical_width, depth + 1))
    return parts


def segment(mask: np.ndarray) -> tuple[np.ndarray, list[Box]]:
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    parts = sorted(_components(clean), key=lambda part: -part[4])[:200]
    if not parts:
        return clean, []
    parts = _division(parts)
    # Ana satırı, yalnız kalan gölge ve lekelere göre önceliklendir.
    centers = np.array([y + h / 2 for _, y, _, h, _ in parts])
    sizes = np.array([max(w, h) for _, _, w, h, _ in parts])
    area = np.array([p[4] for p in parts])
    typical = np.median(sizes[:min(7, len(parts))])
    radius = max(5, 0.62 * typical)
    weights = np.sqrt(np.minimum(area, typical ** 2 * 0.4))
    scores = [weights[abs(centers - c) <= radius].sum() for c in centers]
    row = centers[np.argmax(scores)]
    line = [p for p, center, size in zip(parts, centers, sizes)
            if abs(center - row) <= radius and size >= typical * 0.26
            and p[4] >= max(4, typical ** 2 * 0.01)]
    if not line:
        return clean, []
    widths = [w for _, _, w, h, _ in line if h > 0.5 * typical]
    typical_width = min(np.median(widths), 0.8 * typical) if widths else typical
    boxes = []
    for x, y, w, h, _ in line:
        boxes.extend(_split(clean, (x, y, w, h), min(typical_width, h * 0.8)))
    return clean, sorted(boxes)


def analyze(image: np.ndarray, method="sauvola", ink="auto") -> Analysis:
    """BGR fotoğrafı işle. Tüm koordinatlar döndürülen sayfaya göredir."""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 24:
        raise ValueError("A color image of at least 24 × 24 pixels is required.")
    if ink not in ("auto", "blue", "dark"):
        raise ValueError("Expected auto, blue or dark ink.")
    scale = min(1, 2000 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    paper, rectified = _paper(image)
    normalized = _normalize(paper, ink)
    mask = threshold(normalized, method)
    paper, normalized, mask = _deskew(paper, normalized, mask)
    clean, boxes = segment(mask)
    overlay = paper.copy()
    symbols = []
    for x, y, w, h in boxes:
        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), (47, 161, 18), 2)
        symbols.append(normalize_symbol(clean[y:y + h, x:x + w]))
    return Analysis(paper, normalized, clean, boxes, symbols, rectified, overlay)
