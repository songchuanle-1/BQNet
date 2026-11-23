"""Training-only Bidirectional Hard Query Mining."""

import torch
from torch import nn
from torch.nn import functional as F


class BHQM(nn.Module):
    """Mine the farthest same-label and nearest opposite-label query per anchor."""

    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, queries, indices):
        labels = torch.zeros(queries.shape[:2], dtype=torch.bool, device=queries.device)
        for batch, (matched, _) in enumerate(indices):
            labels[batch, matched] = True

        distance = torch.cdist(queries, queries, p=2)
        same = labels.unsqueeze(2) == labels.unsqueeze(1)
        diagonal = torch.eye(queries.size(1), dtype=torch.bool, device=queries.device)
        hardest_positive = distance.masked_fill(~(same & ~diagonal), -torch.inf).max(-1).values
        hardest_negative = distance.masked_fill(same, torch.inf).min(-1).values
        valid = (hardest_positive != -torch.inf) & (hardest_negative != torch.inf)
        if not valid.any():
            return torch.tensor(0.0, device=queries.device, requires_grad=True)

        negative, positive = hardest_negative[valid], hardest_positive[valid]
        return F.margin_ranking_loss(negative, positive, torch.ones_like(negative), margin=self.margin)
