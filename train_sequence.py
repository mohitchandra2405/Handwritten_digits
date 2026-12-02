"""Train a CTC reader on synthetic multi-digit numbers composed from MNIST."""

import copy
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from data import get_splits
from model import DigitSequenceRecognizer

SEED = 42
MAX_DIGITS = 6
BATCH_SIZE = 64
TRAIN_SEQUENCES = 12_000
VALIDATION_SEQUENCES = 2_000
EPOCHS = 12
LEARNING_RATE = 0.001
IMAGE_HEIGHT = 32
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_PATH = ARTIFACTS_DIR / "digit_sequence.pth"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_raw_subset(subset):
    """Return raw MNIST images and labels for a project train/validation split."""
    base = subset.dataset
    datasets = base.datasets if isinstance(base, ConcatDataset) else [base]
    all_images = torch.cat([dataset.data for dataset in datasets]).numpy()
    all_labels = torch.cat([dataset.targets for dataset in datasets]).numpy()
    indices = np.asarray(subset.indices, dtype=np.int64)
    return all_images[indices], all_labels[indices]


class SyntheticNumberDataset(Dataset):
    """Create variable-length handwritten numbers from individual MNIST digits."""

    def __init__(self, images, labels, sample_count: int, seed: int):
        self.images = images
        self.labels = labels
        self.sample_count = sample_count
        self.seed = seed
        self.epoch = 0
        self.indices_by_digit = [
            np.flatnonzero(labels == digit)
            for digit in range(10)
        ]

    def __len__(self):
        return self.sample_count

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _make_digit(self, digit: int, rng: np.random.Generator) -> np.ndarray:
        sample_index = int(rng.choice(self.indices_by_digit[digit]))
        source = Image.fromarray(self.images[sample_index])
        pixels = np.asarray(source)
        rows, columns = np.where(pixels > 18)
        source = source.crop(
            (
                int(columns.min()),
                int(rows.min()),
                int(columns.max()) + 1,
                int(rows.max()) + 1,
            )
        )

        angle = float(rng.uniform(-7.0, 7.0))
        source = source.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=0,
        )
        target_height = int(rng.integers(22, 31))
        aspect_jitter = float(rng.uniform(0.88, 1.12))
        target_width = max(
            5,
            round(source.width * target_height / max(1, source.height) * aspect_jitter),
        )
        source = source.resize(
            (target_width, target_height),
            Image.Resampling.LANCZOS,
        )
        if rng.random() < 0.20:
            source = source.filter(ImageFilter.MaxFilter(3))
        return np.asarray(source, dtype=np.uint8)

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * self.sample_count + index)
        digit_count = int(rng.integers(1, MAX_DIGITS + 1))
        labels = [int(rng.integers(0, 10)) for _ in range(digit_count)]
        patches = [self._make_digit(digit, rng) for digit in labels]

        margins = int(rng.integers(0, 4))
        positions = []
        cursor = margins
        gaps = [-3, -2, -1, 0, 1, 2, 4, 6]
        gap_weights = [0.04, 0.08, 0.17, 0.24, 0.20, 0.14, 0.09, 0.04]
        for patch_index, patch in enumerate(patches):
            positions.append(cursor)
            cursor += patch.shape[1]
            if patch_index < len(patches) - 1:
                cursor += int(rng.choice(gaps, p=gap_weights))
        width = max(4, cursor + margins)

        number = np.zeros((IMAGE_HEIGHT, width), dtype=np.uint8)
        for patch, x_position in zip(patches, positions):
            vertical_jitter = int(rng.integers(-2, 3))
            y_position = max(
                0,
                min(IMAGE_HEIGHT - patch.shape[0], (IMAGE_HEIGHT - patch.shape[0]) // 2 + vertical_jitter),
            )
            patch_right = min(width, x_position + patch.shape[1])
            patch_width = patch_right - x_position
            number[y_position:y_position + patch.shape[0], x_position:patch_right] = np.maximum(
                number[y_position:y_position + patch.shape[0], x_position:patch_right],
                patch[:, :patch_width],
            )

        if rng.random() < 0.35:
            scale_x = float(rng.uniform(0.78, 1.18))
            scaled_width = max(4, round(width * scale_x))
            number = np.asarray(
                Image.fromarray(number).resize(
                    (scaled_width, IMAGE_HEIGHT),
                    Image.Resampling.BILINEAR,
                ),
                dtype=np.uint8,
            )

        tensor = torch.from_numpy(number.copy()).to(torch.float32).div_(255.0)
        return tensor.unsqueeze(0), torch.tensor(labels, dtype=torch.long)


def collate_numbers(batch):
    images, label_sequences = zip(*batch)
    widths = [image.shape[-1] for image in images]
    aligned_widths = [max(4, ((width + 3) // 4) * 4) for width in widths]
    max_width = max(aligned_widths)

    padded_images = torch.zeros(
        (len(images), 1, IMAGE_HEIGHT, max_width),
        dtype=torch.float32,
    )
    for row, (image, width) in enumerate(zip(images, widths)):
        padded_images[row, :, :, :width] = image

    label_lengths = torch.tensor([len(labels) for labels in label_sequences], dtype=torch.long)
    targets = torch.cat(label_sequences)
    input_lengths = torch.tensor([width // 4 for width in aligned_widths], dtype=torch.long)
    return padded_images, targets, label_lengths, input_lengths


def decode_batch(logits, input_lengths):
    predictions = []
    best_classes = logits.argmax(dim=-1).cpu()
    for row, length in enumerate(input_lengths.tolist()):
        decoded = []
        previous = DigitSequenceRecognizer.BLANK_INDEX
        for class_index in best_classes[row, :length].tolist():
            if class_index != DigitSequenceRecognizer.BLANK_INDEX and class_index != previous:
                decoded.append(class_index)
            previous = class_index
        predictions.append(decoded)
    return predictions


def evaluate(model, loader, loss_function, device):
    model.eval()
    total_loss = 0.0
    exact_matches = 0
    seen = 0

    with torch.inference_mode():
        for images, targets, label_lengths, input_lengths in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images, input_lengths)
            log_probabilities = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = loss_function(log_probabilities, targets, input_lengths, label_lengths)
            predictions = decode_batch(logits, input_lengths)

            offset = 0
            for prediction, length in zip(predictions, label_lengths.tolist()):
                expected = targets[offset:offset + length].cpu().tolist()
                offset += length
                exact_matches += int(prediction == expected)
            total_loss += loss.item() * len(images)
            seen += len(images)

    return total_loss / max(1, seen), exact_matches / max(1, seen)


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
    print(f"Using device: {device}")
    print("Loading MNIST train and validation splits...")

    train_subset, validation_subset, _ = get_splits(
        data_dir=DATA_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        verbose=True,
    )
    train_images, train_labels = get_raw_subset(train_subset)
    validation_images, validation_labels = get_raw_subset(validation_subset)

    train_data = SyntheticNumberDataset(
        train_images,
        train_labels,
        sample_count=TRAIN_SEQUENCES,
        seed=SEED,
    )
    validation_data = SyntheticNumberDataset(
        validation_images,
        validation_labels,
        sample_count=VALIDATION_SEQUENCES,
        seed=SEED + 1_000_000,
    )
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_numbers,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_numbers,
    )

    model = DigitSequenceRecognizer().to(device)
    loss_function = nn.CTCLoss(
        blank=DigitSequenceRecognizer.BLANK_INDEX,
        zero_infinity=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    best_weights = None
    best_epoch = 0

    print(
        f"Training on {TRAIN_SEQUENCES:,} synthetic numbers per epoch for "
        f"{EPOCHS} epochs; validating on {VALIDATION_SEQUENCES:,} numbers."
    )
    for epoch in range(EPOCHS):
        train_data.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        seen = 0

        for images, targets, label_lengths, input_lengths in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, input_lengths)
            log_probabilities = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = loss_function(log_probabilities, targets, input_lengths, label_lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * len(images)
            seen += len(images)

        validation_loss, validation_accuracy = evaluate(
            model,
            validation_loader,
            loss_function,
            device,
        )
        scheduler.step(validation_accuracy)
        training_loss = total_loss / max(1, seen)
        is_best = validation_accuracy > best_accuracy
        if is_best:
            best_accuracy = validation_accuracy
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, MODEL_PATH)

        marker = " [BEST]" if is_best else ""
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train CTC Loss: {training_loss:.4f} | "
            f"Validation CTC Loss: {validation_loss:.4f} | "
            f"Exact number accuracy: {validation_accuracy:.2%}{marker}",
            flush=True,
        )

    if best_weights is None:
        raise RuntimeError("Sequence training did not produce model weights.")
    print(
        f"Saved sequence reader to {MODEL_PATH} "
        f"(best validation accuracy {best_accuracy:.2%}, epoch {best_epoch})."
    )


if __name__ == "__main__":
    main()
