"""Training script for DigitCNN using the stratified 80/10/10 data split.

Saves the model weights from the epoch with the best validation accuracy to artifacts/digit_cnn.pth.
Never evaluates or touches the test split.
"""

import copy
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import get_splits
from model import DigitCNN

SEED = 42
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 0.001
ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ROOT_DIR / "data"


def set_seed(seed: int = SEED):
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def evaluate(model: nn.Module, loader: DataLoader, loss_function: nn.Module, device: torch.device):
    """Compute average loss and accuracy over a DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            scores = model(images)
            loss = loss_function(scores, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (scores.argmax(dim=1) == labels).sum().item()

    average_loss = total_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    return average_loss, accuracy


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Optimize CPU threading if running on CPU
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))

    # Obtain 80/10/10 stratified datasets (56,000 train / 7,000 val / 7,000 test)
    # The test set is deliberately never touched during training or model selection.
    train_data, val_data, _ = get_splits(data_dir=DATA_DIR, artifacts_dir=ARTIFACTS_DIR, verbose=True)

    use_pinned_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pinned_memory,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pinned_memory,
    )

    model = DigitCNN().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    best_weights = None

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / "digit_cnn.pth"

    print("\nStarting CNN training (40 epochs)...")
    for epoch in range(EPOCHS):
        model.train()
        total_training_loss = 0.0
        train_correct = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            scores = model(images)
            loss = loss_function(scores, labels)
            loss.backward()
            optimizer.step()

            total_training_loss += loss.item() * labels.size(0)
            train_correct += (scores.argmax(dim=1) == labels).sum().item()

        average_training_loss = total_training_loss / len(train_data)
        training_accuracy = train_correct / len(train_data)

        val_loss, val_accuracy = evaluate(model, val_loader, loss_function, device)

        is_best = False
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())
            is_best = True

        best_flag = " [BEST]" if is_best else ""
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS:02d} | "
            f"Train Loss: {average_training_loss:.4f} | "
            f"Train Acc: {training_accuracy:.2%} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.2%}{best_flag}"
        )

    # Save the model weights from the epoch with the best validation accuracy
    if best_weights is not None:
        torch.save(best_weights, model_path)
        print(f"\nTraining complete!")
        print(f"Best validation accuracy: {best_val_accuracy:.2%} at Epoch {best_epoch:02d} (Val Loss: {best_val_loss:.4f})")
        print(f"Saved best model weights to: {model_path}")
    else:
        raise RuntimeError("No model weights recorded during training.")


if __name__ == "__main__":
    main()
