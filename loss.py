import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')

        pt = torch.exp(-ce_loss)

        if self.alpha is not None:
            at = self.alpha.gather(0, targets)
            ce_loss = ce_loss * at

        loss = ((1 - pt) ** self.gamma) * ce_loss

        return loss.mean()