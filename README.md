# Handwritten Number Recognition – CNN-SVM and CTC Sequence Reader

An end-to-end Machine Learning and Computer Vision system comparing a PyTorch **Convolutional Neural Network (CNN)**, an **SVM baseline on raw pixels**, and a **Hybrid CNN-SVM** model on the MNIST dataset using a strict **80/10/10 stratified split**. It also includes a CTC sequence reader for continuous handwritten numbers and an interactive Flask drawing app.

---

## What We've Done

- Kept the original single-digit CNN and CNN-SVM models and their MNIST benchmark results.
- Added and trained a CTC sequence reader that recognizes continuous strings of **1–6 digits**. `train_sequence.py` creates synthetic number strings from the MNIST train split, including tightly spaced and slightly overlapping digits.
- The best sequence checkpoint reached **86.8% exact-number accuracy** on 2,000 generated validation strings (best of 12 epochs). This score is on synthetic MNIST strings, not a real-world handwriting test set.
- Updated the web UI to default to **Sequence Reader** and show confidence by digit position. The original CNN and CNN+SVM modes remain available for separated digits.
- Started the Flask app locally and added VS Code run instructions below.

---

## 📊 Benchmark Results (7,000-Image Stratified Test Split)

Evaluated strictly once on the held-out test split (7,000 images):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Inference Latency / Image |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN-Only** | **99.30%** (6,951/7,000) | 99.30% | 99.30% | 99.30% | **0.266 ms** |
| **SVM-Only (Raw Pixels, 20k subset)** | **96.39%** (6,747/7,000) | 96.42% | 96.36% | 96.38% | 3.560 ms |
| **CNN-SVM Hybrid** | **99.31%** (6,952/7,000) | 99.31% | 99.32% | 99.31% | **0.303 ms** |

> **Key Finding:** The Hybrid CNN-SVM matches and slightly exceeds the pure CNN on accuracy (99.31% vs 99.30%) and Macro F1 (99.31% vs 99.30%), while dramatically outperforming the raw-pixel SVM baseline (96.39%) by leveraging high-level 128-d spatial feature representations.

---

## 🗂️ 80/10/10 Stratified Data Split

The official MNIST train (60,000) and test (10,000) datasets are combined into a single pool of 70,000 images and partitioned via a two-stage stratified split (`seed=42`):

1. **80% (Train) vs 20% (Temp):** 56,000 samples for training, 14,000 held out (stratified by digit class).
2. **50% of Temp:** The 14,000 samples are split equally into **7,000 validation** and **7,000 test** samples (stratified by digit class).

* **Train:** 56,000 samples (80%)
* **Validation:** 7,000 samples (10%)
* **Test:** 7,000 samples (10%) — *Never accessed during training or hyperparameter selection.*

Split indices are generated once and cached in `artifacts/split_indices.npz` by [`data.py`](data.py). All scripts import `get_splits()` from `data.py` to ensure complete reproducibility.

---

## 📁 Project Directory Structure

```text
ml handwrting/
├── data/                       # Downloaded MNIST raw dataset
├── artifacts/
│   ├── digit_cnn.pth           # Retrained CNN weights (best validation epoch: 99.14%)
│   ├── digit_sequence.pth      # CTC sequence reader for continuous multi-digit handwriting
│   ├── digit_cnn_old_split.pth # Backup of weights trained on legacy split
│   ├── digit_svm.joblib        # Trained Hybrid SVM model (StandardScaler + SVC)
│   ├── split_indices.npz       # Saved 80/10/10 stratified split indices
│   ├── extracted_features.npz  # Cached 128-d features for train, val, and test
│   ├── svm_best_params.json    # SVM hyperparameter tuning log and winning config
│   ├── results.json            # Final test evaluation metrics & classification reports
│   └── plots/
│       ├── cm_cnn.png          # Confusion matrix for CNN-only
│       ├── cm_svm_raw.png      # Confusion matrix for SVM on raw pixels
│       ├── cm_hybrid.png       # Confusion matrix for Hybrid CNN-SVM
│       └── comparison_metrics.png # Accuracy & Macro F1 comparison bar chart
├── static/
│   ├── css/style.css           # Modern stylesheet with model toggle styling
│   └── js/app.js               # Canvas drawing logic, pointer events & API handling
├── templates/
│   └── index.html              # HTML5 responsive UI with classifier toggle
├── data.py                     # Data loader and 80/10/10 stratified split generator
├── model.py                    # Single-digit CNN and CTC sequence-reader architectures
├── train.py                    # CNN training loop with best-val checkpointing
├── train_sequence.py           # Synthetic multi-digit sequence training with CTC
├── train_svm.py                # 128-d feature extraction and SVM hyperparameter tuning
├── evaluate.py                 # Multi-model benchmarking on test split and plot generation
├── app.py                      # Flask API for sequence and digit-by-digit inference
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone or Open the Project
```bash
cd "c:\Users\parik\Desktop\ml handwrting"
```

### 2. Install Dependencies
```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run from VS Code
Open the project folder, choose **Terminal → New Terminal**, then run:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in a browser. If `artifacts/digit_sequence.pth` is missing, train the sequence reader first with `.\.venv\Scripts\python.exe train_sequence.py`.

---

## 🚀 Execution Order

To reproduce the complete pipeline from scratch, run the scripts in the following order:

```bash
# 1. Train the CNN on the 80/10/10 split (saves the best validation checkpoint to artifacts/digit_cnn.pth)
.\.venv\Scripts\python.exe train.py

# 2. Extract 128-d features, tune SVM on validation set, and fit final hybrid model (saves artifacts/digit_svm.joblib)
.\.venv\Scripts\python.exe train_svm.py

# 3. Benchmark all models on the 7,000-image test set and generate comparison plots
.\.venv\Scripts\python.exe evaluate.py

# 4. Train the continuous multi-digit sequence reader
.\.venv\Scripts\python.exe train_sequence.py

# 5. Launch the interactive web app
.\.venv\Scripts\python.exe app.py
```

---

## 🧠 System Architecture Details

### 1. Feature Extractor (`model.py`)
```text
Input (1 × 28 × 28)
  │
  ├── Conv2d(1 -> 32, 3x3, pad 1) + ReLU + MaxPool2d(2)  -> (32 × 14 × 14)
  ├── Conv2d(32 -> 64, 3x3, pad 1) + ReLU + MaxPool2d(2) -> (64 × 7 × 7)
  ├── Flatten()                                          -> (3136)
  └── Linear(3136 -> 128) + ReLU()                      -> (128)  <-- extract_features()
  │
  ├── Dropout(0.3)
  └── Linear(128 -> 10)                                 -> Logits (0-9)
```

### 2. Hybrid SVM Classifier (`train_svm.py`)
* Extracts the dense 128-d feature embeddings using `model.extract_features()`.
* Standardizes features using `StandardScaler`.
* Hyperparameters tuned strictly on the validation split over `['linear', 'rbf', 'poly (deg=3)']` and $C \in [0.1, 1.0, 10.0]$:
  * **Winning Hyperparameters:** Kernel: `linear`, $C = 0.1$.
* Refit on the full 56,000 training samples with `probability=True` (Platt scaling).

### 3. Interactive Web Application (`app.py`)
* **Endpoint:** `POST /predict`
  * Accepts `image` (PNG file) and `model` (`"sequence"`, `"hybrid"`, or `"cnn"`; defaults to `"sequence"`).
  * Sequence mode processes the full handwritten line and decodes a variable-length digit string with CTC. CNN and hybrid modes split separated digits and classify them individually.
  * Returns JSON payload:
    ```json
    {
      "prediction": "56",
      "digits": [
        {"digit": 5, "confidence": 0.97, "probabilities": [0.002, 0.002, 0.003, 0.003, 0.010, 0.970, 0.004, 0.002, 0.002, 0.002]},
        {"digit": 6, "confidence": 0.95, "probabilities": [0.001, 0.001, 0.001, 0.001, 0.002, 0.020, 0.950, 0.010, 0.012, 0.002]}
      ],
      "model": "sequence"
    }
    ```
  * UI offers the Sequence Reader, CNN + SVM, and CNN Only modes, with confidence bars for each digit position.
