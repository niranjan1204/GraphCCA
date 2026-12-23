"""Graph2Gauss (Bojchevski and Guennemann, 2018): each node is a Gaussian, learned from its words.

The encoder sees only a node's features, so it also places nodes it never saw. Training ranks
nodes by their hop distance: nearer nodes must have a smaller KL divergence than farther ones.
"""

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from graphcca.gae import _to_torch


def hop_sets(adjacency, max_hops):
    """``[N_1, ..., N_K]``: sparse boolean matrices of the nodes exactly ``k`` steps away."""
    step = adjacency.astype(bool).tocsr()
    seen = (step + sp.eye(step.shape[0], dtype=bool)).tocsr()
    sets, current = [], step
    for hop in range(max_hops):
        if hop:
            current = (current @ step).astype(bool)
            current = (current - current.multiply(seen)).tocsr()
            seen = (seen + current).tocsr()
        current.eliminate_zeros()
        sets.append(current.tocsr())
    return sets


class Gaussians(nn.Module):
    def __init__(self, num_inputs, dim, hidden):
        super().__init__()
        self.first = nn.Parameter(nn.init.xavier_uniform_(torch.empty(num_inputs, hidden)))
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.mean = nn.Linear(hidden, dim)
        self.spread = nn.Linear(hidden, dim)
        nn.init.xavier_uniform_(self.mean.weight)
        nn.init.xavier_uniform_(self.spread.weight)

    def forward(self, inputs):
        hidden = torch.relu(torch.sparse.mm(inputs, self.first) + self.bias)
        return self.mean(hidden), nn.functional.elu(self.spread(hidden)) + 1 + 1e-8


def divergence(mean, variance, anchors, others):
    """``KL(N_other || N_anchor)`` for each pair."""
    ratio = variance[others] / variance[anchors]
    gap = (mean[anchors] - mean[others]) ** 2 / variance[anchors]
    return 0.5 * (ratio + gap - 1 - torch.log(ratio)).sum(dim=1)


def graph2gauss(
    adjacency,
    features,
    seed,
    dim=64,
    hidden=512,
    max_hops=2,
    learning_rate=1e-3,
    epochs=600,
    validation=None,
    patience=10,
    hidden_nodes=(),
):
    """Return ``(mean, variance)`` of every node, each ``(num_nodes, dim)``.

    ``dim`` is the size of the mean; the paper's ``L = 128`` is mean and variance together.
    ``hidden_nodes`` are left out of training and encoded from their features afterwards.
    ``validation`` is ``(positive pairs, negative pairs)`` for early stopping.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    features = sp.csr_matrix(features, dtype=np.float32)
    inputs = _to_torch(features)
    visible = np.setdiff1d(np.arange(adjacency.shape[0]), hidden_nodes)
    graph = adjacency.tocsr()[visible][:, visible]
    seen_inputs = _to_torch(features[visible])
    num_nodes = len(visible)

    sets = hop_sets(graph, max_hops)
    counts = np.stack([np.diff(s.indptr) for s in sets])  # (K, n)
    near = sum(sets[1:], sets[0]).tocsr()
    near_keys = np.sort(
        np.repeat(np.arange(num_nodes), np.diff(near.indptr)) * num_nodes + near.indices
    )
    far = num_nodes - 1 - counts.sum(axis=0)
    counts = np.vstack((counts, far))  # the last set holds everything farther than K

    model = Gaussians(features.shape[1], dim, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    pairs = [(a, b) for a in range(len(counts)) for b in range(a + 1, len(counts))]
    anchors_of = [np.flatnonzero((counts[a] > 0) & (counts[b] > 0)) for a, b in pairs]
    anchors = np.concatenate(anchors_of)
    first_set = np.concatenate(
        [np.full(len(x), a) for x, (a, _) in zip(anchors_of, pairs, strict=True)]
    )
    second_set = np.concatenate(
        [np.full(len(x), b) for x, (_, b) in zip(anchors_of, pairs, strict=True)]
    )
    weights = counts[first_set, anchors] * counts[second_set, anchors].astype(np.float64)
    weights = torch.as_tensor(weights / weights.sum(), dtype=torch.float32)

    def sample():
        """One node from each hop set of every node, ``(K + 1, n)``."""
        chosen = np.zeros_like(counts)
        for hop, members in enumerate(sets):
            have = np.flatnonzero(counts[hop] > 0)
            offset = (rng.random(len(have)) * counts[hop][have]).astype(np.int64)
            chosen[hop, have] = members.indices[members.indptr[have] + offset]
        pending = np.flatnonzero(far > 0)
        while len(pending):
            drawn = rng.integers(num_nodes, size=len(pending))
            keys = pending * num_nodes + drawn
            where = np.minimum(np.searchsorted(near_keys, keys), len(near_keys) - 1)
            bad = (near_keys[where] == keys) | (drawn == pending)
            chosen[-1, pending] = drawn
            pending = pending[bad]
        return chosen

    anchor_ids = torch.as_tensor(anchors)
    best, stale, state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        mean, variance = model(seen_inputs)
        chosen = sample()
        closer = torch.as_tensor(chosen[first_set, anchors])
        farther = torch.as_tensor(chosen[second_set, anchors])
        positive = divergence(mean, variance, anchor_ids, closer)
        negative = divergence(mean, variance, anchor_ids, farther)
        loss = (weights * (positive**2 + torch.exp(-negative))).sum()
        loss.backward()
        optimizer.step()
        if validation is not None and epoch % 20 == 0:
            with torch.no_grad():
                mean, variance = model(inputs)
                score = _auc(mean, variance, *validation)
            if score > best:
                best, stale = score, 0
                state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale == patience:
                    break
    if state is not None:
        model.load_state_dict(state)
    with torch.no_grad():
        mean, variance = model(inputs)
    return mean.numpy(), variance.numpy()


def energy_scorer(mean, variance):
    """Scores a pair by minus the KL divergence, averaged over both directions."""
    mean, variance = torch.as_tensor(mean), torch.as_tensor(variance)

    def score(pairs):
        left = torch.as_tensor(np.asarray(pairs[:, 0]))
        right = torch.as_tensor(np.asarray(pairs[:, 1]))
        forward = divergence(mean, variance, left, right)
        backward = divergence(mean, variance, right, left)
        return (-(forward + backward) / 2).numpy()

    return score


def _auc(mean, variance, positives, negatives):
    score = energy_scorer(mean.numpy(), variance.numpy())
    labels = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
    return roc_auc_score(labels, score(np.vstack((positives, negatives))))
