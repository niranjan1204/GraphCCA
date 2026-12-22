"""Graph autoencoder and variational graph autoencoder (Kipf and Welling, 2016)."""

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


class GraphEncoder(nn.Module):
    """Two graph convolutions. ``features=None`` gives the encoder one free vector per node."""

    def __init__(self, num_inputs, hidden, dim, variational):
        super().__init__()
        self.first = nn.Parameter(nn.init.xavier_uniform_(torch.empty(num_inputs, hidden)))
        self.mean = nn.Parameter(nn.init.xavier_uniform_(torch.empty(hidden, dim)))
        self.log_std = (
            nn.Parameter(nn.init.xavier_uniform_(torch.empty(hidden, dim))) if variational else None
        )

    def forward(self, graph, features):
        first = self.first if features is None else torch.sparse.mm(features, self.first)
        hidden = torch.relu(torch.sparse.mm(graph, first))
        mean = torch.sparse.mm(graph, hidden @ self.mean)
        if self.log_std is None:
            return mean, None
        return mean, torch.sparse.mm(graph, hidden @ self.log_std)


def graph_autoencoder(split, features=None, variational=False, hidden=32, dim=16, epochs=300):
    """Train on the training edges and return the node embedding with the best validation AUC.

    Each epoch contrasts the training edges with as many random pairs, which matches the
    class-balanced reconstruction loss of the paper in expectation.
    """
    num_nodes = split.train_adjacency.shape[0]
    graph = _to_torch(_normalise(split.train_adjacency + sp.eye(num_nodes)))
    inputs = None
    if features is not None:
        features = sp.csr_matrix(features, dtype=np.float32)
        sums = np.asarray(features.sum(axis=1)).ravel()
        inputs = _to_torch(sp.diags(1 / np.where(sums == 0, 1, sums)) @ features)
    num_inputs = num_nodes if features is None else features.shape[1]
    model = GraphEncoder(num_inputs, hidden, dim, variational)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    positives = torch.as_tensor(split.train_pos)
    loss_function = nn.functional.binary_cross_entropy_with_logits

    val_pairs = np.vstack((split.val_pos, split.val_neg))
    val_labels = np.r_[np.ones(len(split.val_pos)), np.zeros(len(split.val_neg))]
    best_score, best = -1.0, None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        mean, log_std = model(graph, inputs)
        sample = mean if log_std is None else mean + torch.randn_like(mean) * log_std.exp()
        negatives = torch.randint(num_nodes, positives.shape)
        pos = (sample[positives[:, 0]] * sample[positives[:, 1]]).sum(1)
        neg = (sample[negatives[:, 0]] * sample[negatives[:, 1]]).sum(1)
        loss = 0.5 * (
            loss_function(pos, torch.ones_like(pos)) + loss_function(neg, torch.zeros_like(neg))
        )
        if log_std is not None:
            divergence = -0.5 * (1 + 2 * log_std - mean**2 - (2 * log_std).exp()).sum(1)
            loss = loss + divergence.mean() / num_nodes
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            embedding = model(graph, inputs)[0].numpy()
        scores = np.sum(embedding[val_pairs[:, 0]] * embedding[val_pairs[:, 1]], axis=1)
        score = roc_auc_score(val_labels, scores)
        if score > best_score:
            best_score, best = score, embedding.copy()
    return best


def _normalise(adjacency):
    scale = sp.diags(1 / np.sqrt(np.asarray(adjacency.sum(axis=1)).ravel()))
    return scale @ adjacency @ scale


def _to_torch(matrix):
    matrix = matrix.tocoo()
    indices = torch.as_tensor(np.vstack((matrix.row, matrix.col)), dtype=torch.long)
    values = torch.as_tensor(matrix.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, matrix.shape, check_invariants=False).coalesce()
