# Handwritten Math Reader

An image-based handwritten mathematical expression recognition system built with Python, OpenCV, CNN, and HOG + SVM.

Handwritten Math Reader is a Streamlit application that recognizes handwritten arithmetic expressions from photographs, processes the input image, identifies individual mathematical symbols, and calculates the resulting expression.

The application includes two pretrained recognition models: a 16-class Convolutional Neural Network (CNN) and a HOG + Linear SVM classifier.

## Features

- **Handwritten Expression Recognition:** Recognizes handwritten digits and arithmetic operators.
- **Image Processing:** Perspective correction, illumination normalization, thresholding, and segmentation.
- **Two Recognition Models:** CNN and HOG + SVM predictions can be compared.
- **Multiple Thresholding Methods:** Otsu, Adaptive Gaussian, and Sauvola.
- **Ink Detection:** Supports automatic, blue ink, and dark ink detection.
- **Interactive Interface:** Upload photographs, review predictions, and manually correct recognized expressions.
- **Evaluation Tools:** Compare recognition performance under different image conditions.
- **Offline Evaluation Reports:** Generate HTML reports and CSV evaluation results.

### Supported Symbols

`0–9`, `+`, `−`, `×`, `÷`, `(`, `)`

## Technologies

- Python
- Streamlit
- OpenCV
- PyTorch
- ONNX Runtime
- NumPy
- scikit-learn
- Pillow
- Pandas

## Installation and Usage

### Windows

1. Extract the project ZIP file into a folder.
2. Make sure Python 3.12–3.14 (64-bit) is installed.
3. Double-click `BASLAT.bat`.
4. The launcher automatically creates a `.venv` environment and installs the required dependencies.
5. Open the local address displayed in the terminal if the browser does not launch automatically.

Keep the terminal open while using the application. Press `Ctrl+C` to stop it.

### Manual Installation

Open the project directory in VS Code and run:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

For VS Code, select `.venv\Scripts\python.exe` as the Python interpreter.

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

## Using the Application

1. Open the application in your browser.
2. Check the built-in **Grid paper** example.
3. Upload a JPG or PNG photograph using **Upload photo**.
4. Make sure the mathematical expression is written on a single line.
5. Select the appropriate ink option if necessary.
6. Compare the predictions produced by CNN and HOG + SVM.
7. Review or manually correct the recognized expression.
8. Inspect the intermediate image processing stages and download generated masks and 28×28 symbol images.

The built-in Grid paper example contains the expression `12+3×4`, with an expected result of `24`.

## Image Processing Pipeline

The system processes handwritten mathematical expressions through several stages.

### 1. Perspective Correction

The system detects the document boundaries using Canny edges and quadrilateral detection. If four corners are identified, a homography transformation corrects the perspective.

### 2. Illumination Normalization

The background is estimated using morphological operations and smoothing. The image is normalized to reduce the effects of uneven lighting.

### 3. Thresholding

Three thresholding methods are supported:

- Otsu
- Adaptive Gaussian
- Sauvola

### 4. Symbol Segmentation

Connected components are detected and processed to separate individual mathematical symbols. Small gaps are handled, and division symbols are reconstructed when necessary.

### 5. Symbol Recognition

Each segmented symbol is resized and centered within a 28×28 image.

Two independent recognition models classify the symbols:

- CNN
- HOG + Linear SVM

### 6. Arithmetic Evaluation

The recognized expression is evaluated using arithmetic parsing with exact fractions.

Parentheses, unary operators, multiplication, division, addition, and subtraction are supported.

## Model Performance

The project includes pretrained models evaluated on 15,053 individual symbols across three datasets.

### Individual Symbol Classification

| Dataset | Samples | CNN | HOG + SVM |
|---|---:|---:|---:|
| MNIST Test | 10,000 | 98.74% | 96.95% |
| HASYv2 Fold 1 Test | 312 | 98.40% | 95.51% |
| CROHME 2013 Local Split | 4,741 | 97.76% | 96.60% |
| **Total** | **15,053** | **98.43%** | **96.81%** |

### End-to-End Evaluation

The benchmark contains 60 synthetic arithmetic expressions and five image conditions, resulting in 300 images.

| Thresholding Method | CNN Symbol Accuracy | CNN Expression Accuracy | SVM Symbol Accuracy | SVM Expression Accuracy |
|---|---:|---:|---:|---:|
| Otsu | 95.61% | 79.00% | 94.81% | 74.00% |
| Adaptive Gaussian | 95.51% | 78.67% | 94.03% | 73.00% |
| Sauvola | 95.34% | 77.33% | 94.34% | 72.33% |

These results are based on synthetic benchmark images and do not necessarily represent performance on real camera photographs.

Detailed evaluation reports are available in `benchmark_results/report.html`.

## Real-World Image Evaluation

The project supports testing with real photographs through a CSV manifest.

Create a `fotograflar/manifest.csv` file:

```csv
file,expression,condition
foto01.jpg,12+3×4,clean
foto02.jpg,(18-6)÷3,shadow
```

Supported image conditions include:

- `clean`
- `shadow`
- `blur`
- `rotation`
- `noise`

Run the evaluation:

```bash
python evaluate.py fotograflar/manifest.csv --out fotograf_sonuclari
```

Additional evaluation commands:

```bash
python evaluate.py benchmark/manifest.csv --out benchmark_results --augment --synthetic
python -m unittest discover -s tests
```

The generated reports include:

- `report.html`
- `summary.csv`
- `predictions.csv`
- `confusion.csv`

## Project Structure

```text
MatematikOCR/
│
├── main.py
├── vision.py
├── recognition.py
├── arithmetic.py
├── evaluate.py
├── train.py
├── benchmark.py
├── study.py
├── profile_pipeline.py
├── audit_data.py
├── make_examples.py
│
├── models/
│   ├── metrics.json
│   ├── cnn_confusion.csv
│   └── svm_confusion.csv
│
├── examples/
├── benchmark/
├── tests/
├── data/
│
├── requirements.txt
├── requirements-train.txt
├── Egitim.ipynb
└── BASLAT.bat
```

## Model Training

The project includes a Google Colab notebook named `Egitim.ipynb` for reproducing the training process.

The notebook handles:

- Dataset downloading
- Data preprocessing
- CNN training
- HOG + SVM training
- ONNX model export
- Benchmark evaluation

For local training:

```bash
python -m pip install -r requirements-train.txt
python train.py --data data --epochs 7 --per-class 3000 --seed 42
python make_examples.py --data data
python benchmark.py --data data
```

The training process uses MNIST, HASYv2, and CROHME datasets.

A balanced training dataset of 48,000 samples is created using 3,000 samples per class, with augmentation applied to underrepresented classes.

## Additional Experiments

The following commands reproduce additional experiments:

```bash
python evaluate.py benchmark/manifest.csv --out benchmark_results --augment --synthetic
python study.py
python profile_pipeline.py --out timing.csv
```

For dataset auditing:

```bash
python audit_data.py --data data --out audit_data.json
```

These experiments generate additional classification metrics, ablation results, bootstrap analysis, pipeline timing measurements, and dataset audit reports.

## Limitations

The system may experience recognition errors under certain conditions:

- Heavy shadows and uneven illumination
- Handwriting that overlaps with grid lines
- Symbols outside the camera frame
- Overlapping or connected symbols
- Adjacent symbols without clear segmentation boundaries

The current implementation does not support decimal numbers, fractions written as fraction bars, exponents, implicit multiplication, or multiline expressions.

## References and Datasets

The project uses the following datasets and research resources:

- MNIST — LeCun, Cortes, and Burges.
- HASYv2 — Martin Thoma (2017).
- CROHME — Handwritten mathematical expression datasets.
- OpenCV Documentation.
- scikit-learn Documentation.

Research references:

- Gonzalez and Woods, *Digital Image Processing*.
- Otsu, N. (1979), *A Threshold Selection Method from Gray-Level Histograms*.
- Sauvola and Pietikäinen (2000), *Adaptive Document Image Binarization*.
- Dalal and Triggs (2005), *Histograms of Oriented Gradients for Human Detection*.
- LeCun et al. (1998), *Gradient-Based Learning Applied to Document Recognition*.

Dataset licensing conditions apply to the redistributed and derived CROHME-related data. See the original dataset sources and their respective licenses before redistribution.

## Development

This project was developed as part of an academic project, with support from OpenAI Codex.

For additional information about the experiments, student contributions, and technical evaluation, refer to the CENG471 project report and its appendices.
