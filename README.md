# Handwritten Digit Recognition – Hybrid CNN-SVM System

An end-to-end Machine Learning and Computer Vision system comparing a PyTorch **Convolutional Neural Network (CNN)**, an **SVM baseline on raw pixels**, and a **Hybrid CNN-SVM** model on the MNIST dataset using a strict **80/10/10 stratified split**. Includes an interactive Flask web application with a live drawing canvas and model switcher.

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
├── model.py                    # DigitCNN architecture with extract_features()
├── train.py                    # CNN training loop with best-val checkpointing
├── train_svm.py                # 128-d feature extraction and SVM hyperparameter tuning
├── evaluate.py                 # Multi-model benchmarking on test split and plot generation
├── app.py                      # Flask REST API server with dual-model inference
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
pip install -r requirements.txt
```

---

## 🚀 Execution Order

To reproduce the complete pipeline from scratch, run the scripts in the following order:

```bash
# 1. Train the CNN on the 80/10/10 split (saves the best validation checkpoint to artifacts/digit_cnn.pth)
python train.py

# 2. Extract 128-d features, tune SVM on validation set, and fit final hybrid model (saves artifacts/digit_svm.joblib)
python train_svm.py

# 3. Benchmark all models on the 7,000-image test set and generate comparison plots
python evaluate.py

# 4. Launch the interactive web app
python app.py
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
  * Accepts `image` (PNG file) and `model` (`"hybrid"` or `"cnn"`, defaults to `"hybrid"`).
  * Automatically applies MNIST centering: crops ink bounding box $\rightarrow$ scales aspect-ratio to 20×20 box $\rightarrow$ centers inside 28×28 canvas.
  * Returns JSON payload:
    ```json
    {
      "digit": 7,
      "confidence": 0.9958,
      "probabilities": [0.0000, 0.0000, 0.0038, 0.0003, ..., 0.9958, ...],
      "model": "hybrid"
    }
    ```
  * UI includes a segmented toggle (`CNN + SVM` vs `CNN Only`) and animated probability bars for digits 0–9.
