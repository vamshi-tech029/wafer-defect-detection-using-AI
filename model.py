import torch.nn as nn
from torchvision import models


def get_model(num_classes):
    model = models.resnet18(weights=None)

    # 🔥 CHANGE INPUT CHANNELS FROM 3 → 3 (custom input, not RGB)
    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    # 🔥 FINAL LAYER
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model