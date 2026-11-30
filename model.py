import torch.nn as nn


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
