import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy loss for multi-class segmentation."""

    def __init__(self, num_classes=4, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.num_classes  = num_classes
        self.ce_weight    = ce_weight
        self.dice_weight  = dice_weight
        self.ce           = nn.CrossEntropyLoss()

    def forward(self, pred, target):
        ce_loss   = self.ce(pred, target)
        dice_loss = self._dice(pred, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss

    def _dice(self, pred, target):
        pred_soft = F.softmax(pred, dim=1)
        loss = 0.0
        for c in range(1, self.num_classes):   # skip background
            p = pred_soft[:, c]
            t = (target == c).float()
            intersection = (p * t).sum()
            loss += 1.0 - (2.0 * intersection + 1e-8) / (p.sum() + t.sum() + 1e-8)
        return loss / (self.num_classes - 1)
