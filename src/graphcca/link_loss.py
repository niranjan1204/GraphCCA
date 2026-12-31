"""The citation-link loss that the linked baselines add to their own training loss."""

import torch
from torch import nn


class LinkLoss(nn.Module):
    """Logistic loss that scores linked pairs above unlinked ones by scaled cosine similarity.

    Negatives are random pairs, with ``hard_fraction`` of them replaced by pairs two links
    apart.
    """

    def __init__(self, edges, hard_pairs, weight, hard_fraction, num_nodes, batch_size, pool=None):
        super().__init__()
        self.edges = torch.as_tensor(edges, dtype=torch.long)
        self.hard_pairs = torch.as_tensor(hard_pairs, dtype=torch.long)
        self.weight = weight
        self.pool = torch.arange(num_nodes) if pool is None else torch.as_tensor(pool).long()
        self.size = min(batch_size, len(self.edges))
        self.hard = int(round(hard_fraction * self.size)) if len(self.hard_pairs) else 0
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    @classmethod
    def build(cls, links, num_nodes, batch_size, pool=None):
        """``None`` when there is nothing to add. Random negatives are drawn from ``pool``."""
        if links is None or not links[2] or not len(links[0]):
            return None
        return cls(*links, num_nodes, batch_size, pool)

    def forward(self, encode):
        """``encode`` maps node ids to their vectors."""
        positives = self.edges[torch.randint(len(self.edges), (self.size,))]
        negatives = self.pool[torch.randint(len(self.pool), (self.size - self.hard, 2))]
        if self.hard:
            chosen = torch.randint(len(self.hard_pairs), (self.hard,))
            negatives = torch.cat((negatives, self.hard_pairs[chosen]))

        def logits(pairs):
            left, right = encode(pairs[:, 0]), encode(pairs[:, 1])
            return self.scale * nn.functional.cosine_similarity(left, right) + self.bias

        softplus = nn.functional.softplus
        loss = softplus(-logits(positives)).mean() + softplus(logits(negatives)).mean()
        return self.weight * loss
