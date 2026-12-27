"""Streamlit interface for handwritten arithmetic."""

import hashlib
import io
import json
import zipfile

import cv2
import numpy as np
import streamlit as st

from arithmetic import evaluate
from main import ROOT, decode, zoom_line
from recognition import Recognizer
from vision import analyze

TITLE = "Handwritten Math Reader"
METHODS = {"otsu": "Otsu", "gaussian": "Adaptive Gaussian", "sauvola": "Sauvola"}
INKS = {"auto": "Automatic", "blue": "Blue ink", "dark": "Black ink"}
EXAMPLES = {"kareli.jpg": "Grid paper", "duz.jpg": "Division", "sayfa.jpg": "Tilted page"}
MODELS = {"cnn": "CNN", "svm": "HOG + SVM"}

st.set_page_config(page_title=TITLE, page_icon="✎", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1100px; padding-top:3.6rem; padding-bottom:3rem}
[data-testid="stMainBlockContainer"] {padding-top:2.2rem}
[data-testid="stToolbar"], [data-testid="InputInstructions"] {display:none}
[data-testid="stDivider"] hr {margin:5px 0}
h1 {letter-spacing:-.04em; font-size:2.45rem !important}
h2,h3 {letter-spacing:-.025em}
[data-testid="stMetricValue"] {color:#12675c; font-weight:650; line-height:1.25}
[data-testid="stImage"] img {border-radius:8px}
[data-testid="stTextInput"] input {font-size:1.12rem; font-variant-numeric:tabular-nums}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_reader():
    return Recognizer()


def export_images(analysis):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        frames = {"page": analysis.paper, "normalized": analysis.normalized,
                  "mask": analysis.mask, "boxes": analysis.overlay}
        frames.update({f"symbol_{i:02}": s for i, s in enumerate(analysis.symbols, 1)})
        for name, frame in frames.items():
            archive.writestr(f"{name}.png", cv2.imencode(".png", frame)[1].tobytes())
    return buf.getvalue()


def solve(text):
    if not text:
        return "—"
    try:
        return str(evaluate(text))
    except ValueError:
        return "Invalid"


def show():
    st.title(TITLE)
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        uploaded = st.file_uploader("Upload photo", type=["jpg", "jpeg", "png"])
        if uploaded is None:
            choice = st.radio("Synthetic examples", list(EXAMPLES), format_func=EXAMPLES.get,
                              horizontal=True)
            raw = (ROOT / "examples" / choice).read_bytes()
        else:
            raw = uploaded.getvalue()
        row = st.columns(2)
        method = row[0].selectbox("Thresholding", list(METHODS), format_func=METHODS.get)
        ink = row[1].selectbox("Ink", list(INKS), format_func=INKS.get)
    photo_id = hashlib.sha256(raw).hexdigest()[:16]
    try:
        image = decode(raw)
        reader = get_reader()
        result = analyze(image, method, ink)
        predictions = {model: reader.predict(result.symbols, model) for model in MODELS}
    except (cv2.error, ValueError, OSError) as exc:
        st.error(f"Image processing failed. {exc}")
        return

    with left:
        if result.boxes:
            st.image(zoom_line(result.overlay, result.boxes), channels="BGR", width="stretch")
        else:
            st.warning("No symbols detected.")
            st.image(image, channels="BGR", width=320)
    with right:
        with st.container(border=True):
            model = st.radio("Classifier", list(MODELS), format_func=MODELS.get, horizontal=True)
            predicted = predictions[model]
            text = st.text_input("Recognized expression", value=predicted,
                                 key=f"expr_{photo_id}_{method}_{ink}_{model}")
            try:
                answer = str(evaluate(text)) if text else "—"
                if len(answer) <= 16:
                    st.metric("Result", answer)
                else:
                    st.write("Result")
                    st.code(answer, wrap_lines=True)
            except ValueError as exc:
                st.warning(str(exc))
            st.divider()
            for key, prediction in predictions.items():
                cols = st.columns([1.5, 1.6, 1], gap="small")
                cols[0].text(MODELS[key])
                cols[1].text(prediction or "—")
                cols[2].text(solve(prediction))

    with st.expander("Image processing steps"):
        pair = st.columns(2)
        pair[0].image(image, channels="BGR", caption="Input photo", width=330)
        pair[1].image(result.overlay, channels="BGR", caption="Symbol boxes", width=330)
        st.image(zoom_line(result.normalized, result.boxes), caption="Illumination correction", width="stretch")
        st.image(zoom_line(result.mask, result.boxes), caption=METHODS[method] + " mask", width="stretch")
        if st.checkbox("Compare thresholds"):
            for col, (code, name) in zip(st.columns(3), METHODS.items()):
                other = result if code == method else analyze(image, code, ink)
                col.image(zoom_line(other.mask, other.boxes),
                          caption=f"{name} · {len(other.boxes)} symbol{'s' if len(other.boxes) != 1 else ''}", width="stretch")
                for key, label in MODELS.items():
                    col.text(f"{label}  {reader.predict(other.symbols, key) or '—'}")
        if result.symbols:
            for start in range(0, len(result.symbols), 12):
                strip = np.hstack(result.symbols[start:start + 12])
                st.image(cv2.resize(strip, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST),
                         caption="28 × 28 pixel symbols")
        if st.button("Prepare images"):
            st.download_button("Download images", export_images(result), "processing_steps.zip",
                               "application/zip", on_click="ignore")
    with st.expander("Model performance"):
        stats = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
        scores = stats["isolated_symbols"]
        count = scores["cnn"]["all"]["samples"]
        st.caption(f"Accuracy on {count:,} held-out symbols · MNIST, HASYv2 and CROHME")
        for col, key in zip(st.columns(2), MODELS):
            col.metric(MODELS[key], f'{scores[key]["all"]["accuracy"] * 100:.2f}%')
        demo = ROOT / "benchmark_results" / "report.html"
        if demo.exists():
            st.download_button("Download synthetic benchmark report", demo.read_bytes(),
                               "benchmark_report.html", "text/html")


show()
