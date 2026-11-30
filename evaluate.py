"""Evaluation script to benchmark CNN-only, SVM-only (raw pixels), and CNN-SVM Hybrid on the 7,000-image test split.

Outputs:
- Full metrics comparison (Accuracy, Macro Precision, Recall, F1, Latency per image)
- Classification reports and confusion matrices for each model
- artifacts/results.json
- artifacts/plots/cm_cnn.png, cm_svm_raw.png, cm_hybrid.png
- artifacts/plots/comparison_metrics.png
"""

import json
import os
from pathlib import Path
import random
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch.utils.data import DataLoader

from data import get_splits
from model import DigitCNN

SEED = 42
ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
DATA_DIR = ROOT_DIR / "data"
CNN_MODEL_PATH = ARTIFACTS_DIR / "digit_cnn.pth"
SVM_MODEL_PATH = ARTIFACTS_DIR / "digit_svm.joblib"
RESULTS_JSON_PATH = ARTIFACTS_DIR / "results.json"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_confusion_matrix(cm: np.ndarray, model_name: str, save_path: Path):
    """Plot and save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    classes = [str(i) for i in range(10)]
    ax.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xticklabels=classes,
        yticklabels=classes,
        title=f"Confusion Matrix – {model_name}",
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_comparison_chart(results: dict, save_path: Path):
    """Plot a comparison bar chart of Accuracy and Macro F1."""
    models = list(results.keys())
    accuracies = [results[m]["accuracy"] * 100 for m in models]
    f1_scores = [results[m]["macro_f1"] * 100 for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy (%)", color="#2563eb")
    rects2 = ax.bar(x + width / 2, f1_scores, width, label="Macro F1 (%)", color="#10b981")

    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison on MNIST 7,000 Test Split")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim([90, 100])
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    # Attach score values above bars
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax.annotate(
            f"{height:.2f}%",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def extract_raw_numpy(dataset) -> tuple[np.ndarray, np.ndarray]:
    """Convert dataset to raw flattened pixels (N, 784) and labels (N,)."""
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    images_list, labels_list = [], []
    for images, labels in loader:
        # images is (B, 1, 28, 28)
        flat = images.view(images.size(0), -1).numpy()
        images_list.append(flat)
        labels_list.append(labels.numpy())
    return np.vstack(images_list), np.concatenate(labels_list)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load the 80/10/10 split
    print("Loading test split (7,000 samples)...")
    train_data, val_data, test_data = get_splits(
        data_dir=DATA_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        verbose=False,
    )
    test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

    # Extract ground truth labels for test set
    y_test = []
    for _, labels in test_loader:
        y_test.append(labels.numpy())
    y_test = np.concatenate(y_test)
    num_test = len(y_test)

    # -------------------------------------------------------------
    # 1. EVALUATE CNN-ONLY
    # -------------------------------------------------------------
    print("\n[1/3] Evaluating CNN-Only model...")
    cnn_model = DigitCNN().to(device)
    cnn_weights = torch.load(CNN_MODEL_PATH, map_location=device, weights_only=True)
    cnn_model.load_state_dict(cnn_weights)
    cnn_model.eval()

    all_cnn_preds = []
    cnn_start = time.perf_counter()
    with torch.inference_mode():
        for images, _ in test_loader:
            images = images.to(device)
            logits = cnn_model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_cnn_preds.append(preds)
    cnn_total_time = time.perf_counter() - cnn_start
    y_pred_cnn = np.concatenate(all_cnn_preds)
    cnn_latency_per_img_ms = (cnn_total_time / num_test) * 1000

    # -------------------------------------------------------------
    # 2. EVALUATE SVM-ONLY (RAW PIXELS BASELINE)
    # -------------------------------------------------------------
    print("\n[2/3] Training and evaluating SVM-Only (raw pixels, 20,000 subset)...")
    X_train_raw, y_train_raw = extract_raw_numpy(train_data)
    X_test_raw, _ = extract_raw_numpy(test_data)

    # 20,000-sample training subset for speed
    rng = np.random.RandomState(SEED)
    subset_indices = rng.choice(len(X_train_raw), size=20000, replace=False)
    X_train_raw_sub = X_train_raw[subset_indices]
    y_train_raw_sub = y_train_raw[subset_indices]

    print("Fitting raw pixel SVM baseline...")
    raw_svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=10.0, random_state=SEED)),
    ])
    t0 = time.time()
    raw_svm_pipeline.fit(X_train_raw_sub, y_train_raw_sub)
    print(f"Raw SVM fit finished in {time.time() - t0:.2f}s.")

    raw_svm_start = time.perf_counter()
    y_pred_svm_raw = raw_svm_pipeline.predict(X_test_raw)
    raw_svm_total_time = time.perf_counter() - raw_svm_start
    raw_svm_latency_per_img_ms = (raw_svm_total_time / num_test) * 1000

    # -------------------------------------------------------------
    # 3. EVALUATE CNN-SVM HYBRID
    # -------------------------------------------------------------
    print("\n[3/3] Evaluating CNN-SVM Hybrid...")
    if not SVM_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Hybrid SVM model not found at {SVM_MODEL_PATH}. Run train_svm.py first!")

    hybrid_svm_pipeline = joblib.load(SVM_MODEL_PATH)

    hybrid_start = time.perf_counter()
    # Extract 128-d features for test images
    all_test_features = []
    with torch.inference_mode():
        for images, _ in test_loader:
            images = images.to(device)
            feats = cnn_model.extract_features(images)
            all_test_features.append(feats.cpu().numpy())
    X_test_feats = np.vstack(all_test_features)
    y_pred_hybrid = hybrid_svm_pipeline.predict(X_test_feats)
    hybrid_total_time = time.perf_counter() - hybrid_start
    hybrid_latency_per_img_ms = (hybrid_total_time / num_test) * 1000

    # -------------------------------------------------------------
    # COMPUTE METRICS & PLOTS
    # -------------------------------------------------------------
    models_dict = {
        "CNN-Only": {
            "preds": y_pred_cnn,
            "latency_ms": cnn_latency_per_img_ms,
            "cm_file": PLOTS_DIR / "cm_cnn.png",
        },
        "SVM-Only (Raw)": {
            "preds": y_pred_svm_raw,
            "latency_ms": raw_svm_latency_per_img_ms,
            "cm_file": PLOTS_DIR / "cm_svm_raw.png",
        },
        "CNN-SVM Hybrid": {
            "preds": y_pred_hybrid,
            "latency_ms": hybrid_latency_per_img_ms,
            "cm_file": PLOTS_DIR / "cm_hybrid.png",
        },
    }

    results = {}
    print("\n" + "=" * 80)
    print("FINAL TEST EVALUATION RESULTS (7,000-sample Stratified Test Split)")
    print("=" * 80)

    header = f"{'Model':<18} | {'Accuracy':<10} | {'Macro Prec':<10} | {'Macro Rec':<10} | {'Macro F1':<10} | {'Latency/Img':<12}"
    print(header)
    print("-" * 80)

    for name, data in models_dict.items():
        preds = data["preds"]
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="macro", zero_division=0)
        rec = recall_score(y_test, preds, average="macro", zero_division=0)
        f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        report = classification_report(y_test, preds, digits=4, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, preds)

        plot_confusion_matrix(cm, name, data["cm_file"])

        results[name] = {
            "accuracy": float(acc),
            "macro_precision": float(prec),
            "macro_recall": float(rec),
            "macro_f1": float(f1),
            "latency_per_image_ms": float(data["latency_ms"]),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

        row = (
            f"{name:<18} | "
            f"{acc * 100:>8.2f}% | "
            f"{prec * 100:>8.2f}% | "
            f"{rec * 100:>8.2f}% | "
            f"{f1 * 100:>8.2f}% | "
            f"{data['latency_ms']:>8.3f} ms"
        )
        print(row)

    print("=" * 80)

    # Save comparison chart
    chart_path = PLOTS_DIR / "comparison_metrics.png"
    plot_comparison_chart(results, chart_path)
    print(f"Saved metric comparison chart to: {chart_path}")

    # Save results JSON
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved full evaluation results to: {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    main()
