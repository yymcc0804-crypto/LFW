"""Angular-margin classification and cross-view metric learning."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ArcFace(nn.Module):
    def __init__(self, dimensions, classes, margin, scale):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(classes, dimensions))
        nn.init.xavier_uniform_(self.weight)
        self.margin = margin
        self.scale = scale

    def forward(self, embeddings, labels):
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            cosine = F.linear(F.normalize(embeddings.float()), F.normalize(self.weight.float()))
            correct = cosine.gather(1, labels[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
            angular = correct * math.cos(self.margin)
            angular -= (1 - correct.square()).sqrt() * math.sin(self.margin)
            angular = torch.where(correct > math.cos(math.pi - self.margin), angular,
                                  correct - math.sin(math.pi - self.margin) * self.margin)
            return F.cross_entropy(cosine.scatter(1, labels[:, None], angular) * self.scale, labels)


def contrastive(clean, masked, clean_ids, masked_ids, margin):
    clean = F.normalize(clean.float())
    masked = F.normalize(masked.float())
    distance = 1 - (clean @ masked.T).clamp(-1, 1)
    positives = clean_ids[:, None].eq(masked_ids)
    negatives = ~positives
    positive_loss = distance.square().masked_fill(negatives, 0).sum() / positives.sum().clamp_min(1)
    negative_loss = (margin - distance).clamp_min(0).square().masked_fill(positives, 0).sum()
    return positive_loss + negative_loss / negatives.sum().clamp_min(1), positives.sum(), negatives.sum()
