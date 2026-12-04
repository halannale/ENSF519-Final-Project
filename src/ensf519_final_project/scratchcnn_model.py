"""From-scratch CNN for ASL static letter classification."""

import torch.nn as nn

from .utils import STATIC_LETTERS


def conv_block(in_channels, out_channels):
    """3x3 conv -> batch norm -> ReLU -> 2x2 max pool (halves height and width)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    """Four conv blocks (32 -> 256 channels), global average pooling, linear classifier.

    Expects (batch, 3, 224, 224) input and returns raw logits of shape
    (batch, num_classes), which is what nn.CrossEntropyLoss wants (no softmax here).
    """

    def __init__(self, num_classes=len(STATIC_LETTERS)):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 224x224 -> 112x112
            conv_block(32, 64),    # 112x112 -> 56x56
            conv_block(64, 128),   # 56x56   -> 28x28
            conv_block(128, 256),  # 28x28   -> 14x14
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # 256 x 14 x 14 -> 256 x 1 x 1
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)