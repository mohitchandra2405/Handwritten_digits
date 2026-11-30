"""Train and tune a hybrid CNN-SVM classifier on 128-d features extracted by DigitCNN.

Steps:
1. Load retrained CNN in eval mode.
2. Extract 128-d features for train, val, and test splits using get_splits().
3. Tune SVM (StandardScaler + SVC) over kernels [linear, rbf, poly(deg=3)] and C values
   using only the VALIDATION split. Tuned on a 15,000-sample training subset for speed.
4. Refit the best configuration on the full 56,000 training features with probability=True.
5. Save model to artifacts/digit_svm.joblib and params to artifacts/svm_best_params.json.
"""

import json
from pathlib import Path
import random
import time

import joblib
import numpy as np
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
DATA_DIR = ROOT_DIR / "data"
CNN_MODEL_PATH = ARTIFACTS_DIR / "digit_cnn.pth"
SVM_MODEL_PATH = ARTIFACTS_DIR / "digit_svm.joblib"
SVM_PARAMS_PATH = ARTIFACTS_DIR / "svm_best_params.json"
FEATURES_CACHE_PATH = ARTIFACTS_DIR / "extracted_features.npz"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_features_and_labels(
    model: DigitCNN,
    dataset,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 128-d features and ground-truth labels for a given dataset."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_features = []
    all_labels = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            features = model.extract_features(images)
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.vstack(all_features), np.concatenate(all_labels)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for feature extraction: {device}")

    if not CNN_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained CNN weights not found at {CNN_MODEL_PATH}. Run train.py first!"
        )

    print(f"Loading trained CNN from {CNN_MODEL_PATH}...")
    model = DigitCNN().to(device)
    weights = torch.load(CNN_MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    print("Loading data splits...")
    train_data, val_data, test_data = get_splits(
        data_dir=DATA_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        verbose=False,
    )

    print(f"Extracting 128-d features for Train ({len(train_data):,}), Val ({len(val_data):,}), Test ({len(test_data):,})...")
    start_time = time.time()
    X_train, y_train = extract_features_and_labels(model, train_data, device)
    X_val, y_val = extract_features_and_labels(model, val_data, device)
    X_test, y_test = extract_features_and_labels(model, test_data, device)
    print(f"Feature extraction complete in {time.time() - start_time:.2f}s.")
    print(f"Train features: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Cache extracted features for fast evaluation in evaluate.py
    np.savez_compressed(
        FEATURES_CACHE_PATH,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    print(f"Cached extracted features to {FEATURES_CACHE_PATH}")

    # Hyperparameter tuning on VALIDATION split only
    # Sample 15,000 training features for tuning speed
    SUBSET_SIZE = 15000
    rng = np.random.RandomState(SEED)
    subset_indices = rng.choice(len(X_train), size=SUBSET_SIZE, replace=False)
    X_train_sub = X_train[subset_indices]
    y_train_sub = y_train[subset_indices]

    print(f"\n--- Hyperparameter Tuning on Validation Split (Training subset: {SUBSET_SIZE:,}) ---")
    param_grid = [
        {"kernel": "linear", "C": 0.1},
        {"kernel": "linear", "C": 1.0},
        {"kernel": "linear", "C": 10.0},
        {"kernel": "rbf", "C": 0.1},
        {"kernel": "rbf", "C": 1.0},
        {"kernel": "rbf", "C": 10.0},
        {"kernel": "poly", "C": 0.1, "degree": 3},
        {"kernel": "poly", "C": 1.0, "degree": 3},
        {"kernel": "poly", "C": 10.0, "degree": 3},
    ]

    best_score = -1.0
    best_config = None
    tuning_results = []

    for idx, params in enumerate(param_grid):
        kernel = params["kernel"]
        c_val = params["C"]
        degree = params.get("degree", 3)

        svc = SVC(
            kernel=kernel,
            C=c_val,
            degree=degree,
            random_state=SEED,
        )
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", svc),
        ])

        fit_start = time.time()
        pipeline.fit(X_train_sub, y_train_sub)
        fit_time = time.time() - fit_start

        # Evaluate strictly on the VALIDATION split
        val_score = pipeline.score(X_val, y_val)
        record = {
            "kernel": kernel,
            "C": c_val,
            "degree": degree,
            "val_accuracy": float(val_score),
            "fit_time_sec": round(fit_time, 2),
        }
        tuning_results.append(record)

        is_best = val_score > best_score
        if is_best:
            best_score = val_score
            best_config = params

        marker = " [NEW BEST]" if is_best else ""
        print(
            f"Config {idx + 1:02d}/{len(param_grid):02d} | "
            f"kernel: {kernel:<6} | C: {c_val:>4.1f} | "
            f"degree: {degree} | Val Acc: {val_score:.2%} ({fit_time:.1f}s){marker}"
        )

    print(f"\nBest configuration on Validation split: {best_config} with Val Acc: {best_score:.2%}")

    # Refit the chosen configuration on the FULL 56,000 training features with probability=True
    print(f"\nRefitting best model on full training set ({len(X_train):,} samples) with probability=True...")
    refit_start = time.time()
    final_svc = SVC(
        kernel=best_config["kernel"],
        C=best_config["C"],
        degree=best_config.get("degree", 3),
        probability=True,
        random_state=SEED,
    )
    final_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", final_svc),
    ])
    final_pipeline.fit(X_train, y_train)
    refit_time = time.time() - refit_start
    print(f"Refit complete in {refit_time:.2f}s.")

    # Validation accuracy of the final refitted model
    final_val_acc = final_pipeline.score(X_val, y_val)
    print(f"Final model validation accuracy on full train set fit: {final_val_acc:.2%}")

    # Save fitted model and params
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, SVM_MODEL_PATH)
    print(f"Saved hybrid SVM model to {SVM_MODEL_PATH}")

    save_info = {
        "best_hyperparameters": best_config,
        "validation_accuracy_subset": float(best_score),
        "validation_accuracy_full": float(final_val_acc),
        "refit_time_sec": round(refit_time, 2),
        "all_tuning_results": tuning_results,
    }
    with open(SVM_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(save_info, f, indent=2)
    print(f"Saved tuning metadata to {SVM_PARAMS_PATH}")


if __name__ == "__main__":
    main()
