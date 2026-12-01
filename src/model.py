"""Residual face embeddings and channel/spatial attention."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, resnet50


class SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Sequential(nn.Conv2d(channels, channels // 16, 1),
                                    nn.ReLU(), nn.Conv2d(channels // 16, channels, 1))

    def forward(self, features):
        response = self.weight(features.mean((2, 3), keepdim=True)).sigmoid()
        return features * response


class ECA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        from math import log2
        width = int(abs((log2(channels) + 1) / 2))
        width = width if width % 2 else width + 1
        self.weight = nn.Conv1d(1, 1, width, padding=width // 2, bias=False)

    def forward(self, features):
        response = self.weight(features.mean((2, 3)).unsqueeze(1)).sigmoid()
        return features * response.transpose(1, 2).unsqueeze(-1)


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = nn.Sequential(nn.Conv2d(channels, channels // 16, 1),
                                     nn.ReLU(), nn.Conv2d(channels // 16, channels, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, features):
        average = features.mean((2, 3), keepdim=True)
        maximum = features.amax((2, 3), keepdim=True)
        weighted = features * (self.channel(average) + self.channel(maximum)).sigmoid()
        pooled = torch.cat((weighted.mean(1, keepdim=True), weighted.amax(1, keepdim=True)), 1)
        return weighted * self.spatial(pooled).sigmoid()


class FaceEncoder(nn.Module):
    def __init__(self, backbone, attention, embedding_dim):
        super().__init__()
        self.backbone = {"resnet18": resnet18, "resnet50": resnet50}[backbone](weights=None)
        attention_class = {"none": lambda _channels: nn.Identity(), "se": SE,
                           "eca": ECA, "cbam": CBAM}[attention]
        for stage in (self.backbone.layer1, self.backbone.layer2,
                      self.backbone.layer3, self.backbone.layer4):
            block = stage[-1]
            norm = block.bn3 if backbone == "resnet50" else block.bn2
            attention_layer = attention_class(norm.num_features)
            if backbone == "resnet50":
                block.bn3 = nn.Sequential(norm, attention_layer)
            else:
                block.bn2 = nn.Sequential(norm, attention_layer)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, embedding_dim, bias=False)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB NCHW input")
        return F.normalize(self.backbone(images).float(), dim=1)
