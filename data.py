"""Shared data module for MNIST dataset loading and 80/10/10 stratified split."""

from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SPLIT_FILENAME = "split_indices.npz"


def print_split_stats(name: str, targets: np.ndarray, indices: np.ndarray):
    """Print the size and per-class distribution for a split."""
    split_targets = targets[indices]
    counts = Counter(split_targets)
    sorted_counts = sorted(counts.items())
    print(f"{name} split size: {len(indices):,}")
    print(f"  Per-class counts (0-9): {sorted_counts}")


def get_split_indices(
    all_targets: np.ndarray,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    force_rebuild: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get or create stratified 80/10/10 split indices (56,000 / 7,000 / 7,000).
    Saves to artifacts/split_indices.npz and reloads on later calls.
    """
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    split_file = artifacts_dir / SPLIT_FILENAME

    if split_file.is_file() and not force_rebuild:
        data = np.load(split_file)
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]
        test_idx = data["test_idx"]
        if verbose:
            print(f"Loaded existing stratified split from {split_file}")
    else:
        # First split 80% (56,000) vs 20% (14,000), stratified by label
        total_samples = len(all_targets)
        train_idx, temp_idx = train_test_split(
            np.arange(total_samples),
            test_size=14000,
            stratify=all_targets,
            random_state=42,
        )
        # Split the remaining 20% equally into validation (7,000) and test (7,000)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=7000,
            stratify=all_targets[temp_idx],
            random_state=42,
        )

        np.savez(
            split_file,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )
        if verbose:
            print(f"Created and saved stratified split indices to {split_file}")

    if verbose:
        print("=== MNIST 80/10/10 Stratified Split Confirmation ===")
        print_split_stats("Train", all_targets, train_idx)
        print_split_stats("Validation", all_targets, val_idx)
        print_split_stats("Test", all_targets, test_idx)
        print("====================================================")

    return train_idx, val_idx, test_idx


def get_splits(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    transform: transforms.Compose | None = None,
    verbose: bool = True,
) -> tuple[Subset, Subset, Subset]:
    """
    Load the combined 70,000-image MNIST pool and return (train_dataset, val_dataset, test_dataset)
    subsets according to the stratified 80/10/10 split.
    """
    data_dir = Path(data_dir)
    if transform is None:
        transform = transforms.ToTensor()

    # Load official MNIST train (60k) and test (10k)
    train_mnist = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transform,
    )
    test_mnist = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform,
    )

    combined_dataset = ConcatDataset([train_mnist, test_mnist])

    # Targets array of shape (70000,)
    targets_train = train_mnist.targets.numpy()
    targets_test = test_mnist.targets.numpy()
    all_targets = np.concatenate([targets_train, targets_test])

    train_idx, val_idx, test_idx = get_split_indices(
        all_targets,
        artifacts_dir=artifacts_dir,
        verbose=verbose,
    )

    train_subset = Subset(combined_dataset, train_idx)
    val_subset = Subset(combined_dataset, val_idx)
    test_subset = Subset(combined_dataset, test_idx)

    return train_subset, val_subset, test_subset


if __name__ == "__main__":
    get_splits(verbose=True)
