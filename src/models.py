"""Three models: small CNN from scratch, ResNet18 fine-tuned, ResNet18 as a frozen feature extractor."""
import torch.nn as nn
from torchvision import models


def conv_block(c_in, c_out):
    # conv 3x3 -> batch norm -> ReLU -> 2x2 max pool (halves height and width)
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Baseline. 224x224x3 -> 4 blocks -> 14x14x256 -> global average pool -> 256 -> classes."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 112x112
            conv_block(32, 64),    # 56x56
            conv_block(64, 128),   # 28x28
            conv_block(128, 256),  # 14x14
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def resnet18(num_classes: int, freeze_backbone: bool, dropout: float = 0.0):
    """ImageNet-pretrained ResNet18 with a new last layer for our classes."""
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for p in m.parameters():
            p.requires_grad = False   # backbone weights stay as on ImageNet
    # the new head is created after freezing, so it is trainable in both modes
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    return m


def build_model(name: str, num_classes: int, dropout: float):
    if name == "scratch":
        return SmallCNN(num_classes, dropout)
    if name == "finetune":
        return resnet18(num_classes, freeze_backbone=False, dropout=dropout)
    if name == "frozen":
        return resnet18(num_classes, freeze_backbone=True, dropout=dropout)
    raise ValueError(name)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
