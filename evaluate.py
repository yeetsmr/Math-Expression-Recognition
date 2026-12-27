"""Compare two classifiers and three thresholding methods on a set of images."""

import argparse
import csv
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
import zlib

import cv2
import numpy as np


METHODS = ("otsu", "gaussian", "sauvola")
MODELS = ("cnn", "svm")
GAP = "∅"
ALIASES = str.maketrans({"*": "×", "x": "×", "X": "×", "/": "÷", "−": "-"})


def canonical(text):
    return "".join(text.split()).translate(ALIASES)


def align(truth, prediction):
    """Align symbols by Levenshtein distance, preferring diagonal steps in ties."""
    n, m = len(truth), len(prediction)
    costs = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i, left in enumerate(truth, 1):
        for j, right in enumerate(prediction, 1):
            costs[i][j] = min(
                costs[i - 1][j - 1] + (left != right),
                costs[i - 1][j] + 1,
                costs[i][j - 1] + 1,
            )
    pairs = []
    while n or m:
        if n and m and costs[n][m] == costs[n - 1][m - 1] + (truth[n - 1] != prediction[m - 1]):
            n -= 1
            m -= 1
            pairs.append((truth[n], prediction[m]))
        elif n and costs[n][m] == costs[n - 1][m] + 1:
            n -= 1
            pairs.append((truth[n], GAP))
        else:
            m -= 1
            pairs.append((GAP, prediction[m]))
    return pairs[::-1]


def variants(image, condition, augment, seed):
    yield condition, image
    if not augment or condition != "clean":
        return
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    x = np.arange(width, dtype=np.float32) / width
    y = np.arange(height, dtype=np.float32)[:, None] / height
    edge = x + 0.5 * y - np.float32(rng.uniform(0.6, 0.9))
    shade = 0.48 + 0.52 * np.clip(edge * 5 + 0.5, 0, 1)
    yield "shadow", (image * shade[:, :, None]).astype(np.uint8)
    del edge, shade
    sigma = max(0.8, min(height, width) * 0.002)
    yield "blur", cv2.GaussianBlur(image, (0, 0), sigma)
    angle = rng.choice([-7.0, 7.0])
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(angle), 1)
    yield "rotation", cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    noisy = rng.standard_normal(image.shape, dtype=np.float32)
    noisy *= 12
    noisy += image
    yield "noise", np.clip(noisy, 0, 255, out=noisy).astype(np.uint8)


def read_manifest(path, labels):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"file", "expression", "condition"}.issubset(reader.fieldnames or []):
            raise ValueError("The CSV must contain the columns file, expression and condition.")
        for row in reader:
            name = (row["file"] or "").strip()
            condition = (row["condition"] or "").strip().lower()
            truth = canonical(row["expression"] or "")
            if not name or not condition or not truth or set(truth).difference(labels):
                raise ValueError(f"CSV row {reader.line_num} is incomplete or invalid.")
            yield name, truth, condition


def measure(args):
    from recognition import LABELS, Recognizer
    from vision import analyze

    reader = Recognizer()
    for name, truth, condition in read_manifest(args.manifest, LABELS):
        path = args.manifest.parent / name
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read the image at {path}.")
        # Use the same perturbation for each file across CSV orderings and models.
        seed = args.seed + zlib.crc32(name.encode("utf-8"))
        for test, frame in variants(image, condition, args.augment, seed):
            source = "synthetic" if args.synthetic else "manifest"
            if test != condition:
                source += "+augmentation"
            for method in METHODS:
                symbols = analyze(frame, method=method, ink=args.ink).symbols
                for model in MODELS:
                    prediction = canonical(reader.predict(symbols, model)) if len(symbols) else ""
                    yield dict(source=source, condition=test, method=method, model=model,
                               file=name, truth=truth, prediction=prediction,
                               exact=int(truth == prediction))


def summarize(records):
    groups = defaultdict(Counter)
    matrices = defaultdict(Counter)
    for record in records:
        key = (record["source"], record["condition"], record["method"], record["model"])
        pairs = align(record["truth"], record["prediction"])
        matrices[key].update(pairs)
        counts = groups[key]
        counts["photos"] += 1
        counts["exact"] += record["exact"]
        counts["reference"] += len(record["truth"])
        for expected, found in pairs:
            if expected == found:
                counts["matches"] += 1
            elif expected == GAP:
                counts["insertions"] += 1
            elif found == GAP:
                counts["deletions"] += 1
            else:
                counts["substitutions"] += 1
    rows = []
    for (source, condition, method, model), counts in groups.items():
        errors = counts["substitutions"] + counts["insertions"] + counts["deletions"]
        rows.append(dict(
            source=source, condition=condition, method=method, model=model,
            photos=counts["photos"], exact=counts["exact"], matches=counts["matches"],
            substitutions=counts["substitutions"], insertions=counts["insertions"],
            deletions=counts["deletions"],
            symbol_accuracy=counts["matches"] / (counts["matches"] + errors),
            expression_accuracy=counts["exact"] / counts["photos"],
            cer=errors / counts["reference"],
        ))
    return rows, matrices


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    columns = "".join(f"<th>{escape(label)}</th>" for label in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    return f"<div><table><thead><tr>{columns}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def html_report(args, records, summary, matrices, labels):
    origin = "Synthetic images" if args.synthetic else "Images from the CSV manifest"
    methods = {"otsu": "Otsu", "gaussian": "Adaptive Gaussian", "sauvola": "Sauvola"}
    conditions = {"clean": "Clean", "shadow": "Shadow", "rotation": "Rotation",
                  "noise": "Noise", "blur": "Blur"}
    models = {"cnn": "CNN", "svm": "HOG + SVM"}
    totals = defaultdict(Counter)
    for row in summary:
        totals[row["method"], row["model"]].update({
            key: row[key] for key in ("photos", "exact", "matches", "substitutions", "insertions", "deletions")
        })
    output = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Handwritten expression recognition results</title><style>
body{font:16px/1.5 system-ui;color:#162b3a;max-width:1120px;margin:4% auto;padding:0 4%}
h1,h2{line-height:1.15}h2{margin-top:2rem}div{overflow:auto}
table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}
th,td{text-align:right;padding:.42rem .65rem;border-bottom:1px solid #dae3e8}
th{background:#154f55;color:white}tr:nth-child(even){background:#f2f7f7}
td:first-child,th:first-child{text-align:left}summary{cursor:pointer;padding:8px 0}
details{border-top:1px solid #b9cad4}strong{color:#106159}
</style><body><h1>Handwritten expression recognition results</h1>""",
              f"<p><strong>{origin}</strong> · Ink mode {args.ink} · "
              f"Random seed {args.seed}</p>"]
    if args.augment:
        output.append("<p>Each clean image has four simulated variants with shadow, blur, "
                      "a rotation of ±7° or Gaussian noise. Each set of five shares one source image.</p>")
    combined = []
    for (method, model), group in totals.items():
        errors = group["insertions"] + group["deletions"] + group["substitutions"]
        symbol = group["matches"] / (group["matches"] + errors)
        exact = group["exact"] / group["photos"]
        combined.append((methods[method], models[model], f'{symbol:.2%}',
                         f'{group["exact"]} / {group["photos"]}', f'{exact:.2%}'))
    output.append("<h2>Overall results across all conditions</h2>")
    output.append(table(["Thresholding", "Model", "Symbol accuracy", "Exact matches", "Expression accuracy"], combined))
    output.append("<p>Symbol accuracy is the fraction of matching pairs in a Levenshtein alignment. "
                  "Each insertion, deletion or substitution counts as one error. The character error "
                  "rate (CER) is the number of errors divided by the number of reference symbols. "
                  "Expression accuracy is the fraction of images with an exact match after standardizing "
                  "equivalent operators. Images with no detected symbols count as failures.</p>")
    output.append("<h2>Results by condition</h2>")
    output.append(table(["Source", "Condition", "Thresholding", "Model", "Images", "Symbol accuracy", "Expression accuracy", "CER"],
                        [("Simulated variant" if "+" in r["source"] else "Original image",
                          conditions.get(r["condition"], r["condition"]), methods[r["method"]],
                          models[r["model"]], r["photos"],
                          f'{r["symbol_accuracy"]:.1%}', f'{r["expression_accuracy"]:.1%}', f'{r["cer"]:.1%}')
                         for r in summary]))
    output.append("<h2>Confusion matrices</h2><p>Rows show reference symbols and columns "
                  "show predictions. The ∅ row counts insertions and the ∅ column counts deletions.</p>")
    order = [*labels, GAP]
    for key, counts in matrices.items():
        source, condition, method, model = key
        provenance = "Simulated variant" if "+" in source else "Original image"
        title = escape(" · ".join([provenance, conditions.get(condition, condition), methods[method], models[model]]))
        output.append(f"<details><summary>{title}</summary>")
        output.append(table(["↓ / →", *order],
                            [[a] + [counts[a, b] or "·" for b in order] for a in order]))
        output.append("</details>")
    failed = [r for r in records if not r["exact"]]
    output.append(f"<h2>Incorrect predictions ({len(failed)})</h2>")
    if failed:
        output.append(table(["File", "Source", "Condition", "Thresholding", "Model", "Reference", "Prediction"],
                            [(r["file"], "Simulated variant" if "+" in r["source"] else "Original image",
                              conditions.get(r["condition"], r["condition"]), methods[r["method"]], models[r["model"]],
                              r["truth"], r["prediction"] or GAP) for r in failed]))
    output.append("</body></html>")
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with the columns file, expression and condition")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--augment", action="store_true", help="generate four simulated variants of each clean image")
    parser.add_argument("--synthetic", action="store_true", help="label the input images as synthetic")
    parser.add_argument("--ink", choices=["auto", "blue", "dark"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be zero or positive.")
    from recognition import LABELS
    try:
        records = list(measure(args))
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))
    if not records:
        parser.error("The CSV contains no examples.")
    summary, matrices = summarize(records)
    confusion = [dict(source=source, condition=condition, method=method, model=model,
                      truth=a, prediction=b, count=count)
                 for (source, condition, method, model), counts in matrices.items()
                 for (a, b), count in sorted(counts.items())]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "predictions.csv", records)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "confusion.csv", confusion)
    report = args.out / "report.html"
    report.write_text(html_report(args, records, summary, matrices, LABELS), encoding="utf-8")
    print(report.resolve())


if __name__ == "__main__":
    main()
