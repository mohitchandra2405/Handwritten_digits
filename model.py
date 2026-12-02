import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def extract_features(self, images):
        """Extract the 128-d representation after the first Linear + ReLU."""
        x = self.features(images)
        x = self.classifier[0](x)  # Flatten
        x = self.classifier[1](x)  # Linear(64 * 7 * 7, 128)
        x = self.classifier[2](x)  # ReLU
        return x

    def forward(self, images):
        """Forward pass using extract_features then dropout + final classification layer."""
        features = self.extract_features(images)
        features = self.classifier[3](features)  # Dropout(0.3)
        return self.classifier[4](features)      # Linear(128, 10)


class DigitSequenceRecognizer(nn.Module):
    """Read a variable-width handwritten number with a CTC sequence head."""

    BLANK_INDEX = 10

    def __init__(self, hidden_size: int = 96):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.recurrent = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(hidden_size * 2, 11)

    def forward(self, images, input_lengths=None):
        features = self.features(images)
        features = features.mean(dim=2).transpose(1, 2)

        if input_lengths is None:
            input_lengths = torch.full(
                (features.size(0),),
                features.size(1),
                dtype=torch.long,
            )
        else:
            input_lengths = input_lengths.detach().to(device="cpu", dtype=torch.long)
            input_lengths = input_lengths.clamp(max=features.size(1))

        packed_features = pack_padded_sequence(
            features,
            input_lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, _ = self.recurrent(packed_features)
        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=features.size(1),
        )
        return self.classifier(outputs)
