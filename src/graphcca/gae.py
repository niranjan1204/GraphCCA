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
        first = self.first if features is None else multiply(features, self.first)
        hidden = torch.relu(torch.sparse.mm(graph, first))
        mean = torch.sparse.mm(graph, hidden @ self.mean)
        if self.log_std is None:
            return mean, None
        return mean, torch.sparse.mm(graph, hidden @ self.log_std)


def graph_autoencoder(
    split,
    features=None,
    variational=False,
    hidden=32,
    dim=16,
    epochs=300,
    adversarial=False,
    learning_rate=0.01,
    keep="best",
    apply=None,
):
    """Train on the training edges and return the node embedding.

    ``adversarial`` adds the regulariser of ARGA (Pan et al., 2018): after five reconstruction
    steps a discriminator learns to tell the codes from standard normal draws, and one step of
    the encoder works against it. ``keep="best"`` returns the epoch with the best validation
    AUC, ``"last"`` the final one as the papers do. ``apply`` is ``(adjacency, features)`` of a
    graph to encode with the trained weights instead of the training graph.
    """
    num_nodes = split.train_adjacency.shape[0]
    graph = normalised_graph(split.train_adjacency)
    inputs = None if features is None else row_normalised(features)
    num_inputs = num_nodes if features is None else features.shape[1]
    model = GraphEncoder(num_inputs, hidden, dim, variational)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    reconstruction = _reconstruction_loss(split)
    loss_function = nn.functional.binary_cross_entropy_with_logits
    if adversarial:
        critic = nn.Sequential(
            nn.Linear(dim, 16), nn.ReLU(), nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.001)
        fool_optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        ones, zeros = torch.ones(num_nodes, 1), torch.zeros(num_nodes, 1)

    def encode():
        mean, log_std = model(graph, inputs)
        sample = mean if log_std is None else mean + torch.randn_like(mean) * log_std.exp()
        return mean, log_std, sample

    val_pairs = np.vstack((split.val_pos, split.val_neg))
    val_labels = np.r_[np.ones(len(split.val_pos)), np.zeros(len(split.val_neg))]
    best_score, best = -1.0, None
    for _ in range(epochs):
        for _ in range(5 if adversarial else 1):
            optimizer.zero_grad()
            mean, log_std, sample = encode()
            loss = reconstruction(sample)
            if log_std is not None:
                divergence = -0.5 * (1 + 2 * log_std - mean**2 - (2 * log_std).exp()).sum(1)
                loss = loss + divergence.mean() / num_nodes
            loss.backward()
            optimizer.step()
        if adversarial:
            sample = encode()[2]
            critic_optimizer.zero_grad()
            real = critic(torch.randn(num_nodes, dim))
            fake = critic(sample.detach())
            (loss_function(real, ones) + loss_function(fake, zeros)).backward()
            critic_optimizer.step()
            fool_optimizer.zero_grad()
            loss_function(critic(sample), ones).backward()
            fool_optimizer.step()

        if keep == "best":
            with torch.no_grad():
                embedding = model(graph, inputs)[0].numpy()
            scores = np.sum(embedding[val_pairs[:, 0]] * embedding[val_pairs[:, 1]], axis=1)
            score = roc_auc_score(val_labels, scores)
            if score > best_score:
                best_score = score
                best = {name: value.clone() for name, value in model.state_dict().items()}
    if keep == "best":
        model.load_state_dict(best)
    if apply is not None:
        graph, inputs = normalised_graph(apply[0]), row_normalised(apply[1])
    with torch.no_grad():
        return model(graph, inputs)[0].numpy()


def _reconstruction_loss(split, exact_limit=5000):
    """Cross-entropy of ``sigmoid(z_i' z_j)`` against ``A + I``, the two classes weighted equally.

    Up to ``exact_limit`` nodes every pair is scored, as in the paper; the gradient is written
    out because it is several times faster than autograd there, so the value returned is only a
    surrogate with that gradient. Beyond the limit the training edges are contrasted with as
    many random pairs, which is the same loss in expectation.
    """
    adjacency = split.train_adjacency
    num_nodes = adjacency.shape[0]
    loss_function = nn.functional.binary_cross_entropy_with_logits
    if num_nodes <= exact_limit:
        rows, columns = (torch.as_tensor(i) for i in (adjacency + sp.eye(num_nodes)).nonzero())
        positive_weight = 0.5 / len(rows)
        negative_weight = 0.5 / (num_nodes**2 - len(rows))

        def exact(sample):
            with torch.no_grad():
                residual = torch.sigmoid_(sample @ sample.T)
                linked = residual[rows, columns]
                residual *= negative_weight
                residual[rows, columns] = (linked - 1) * positive_weight
                gradient = 2 * residual @ sample
            return (sample * gradient).sum()

        return exact

    edges = torch.as_tensor(split.train_pos)

    def sampled(sample):
        negatives = torch.randint(num_nodes, edges.shape)
        pos = (sample[edges[:, 0]] * sample[edges[:, 1]]).sum(1)
        neg = (sample[negatives[:, 0]] * sample[negatives[:, 1]]).sum(1)
        return 0.5 * (
            loss_function(pos, torch.ones_like(pos)) + loss_function(neg, torch.zeros_like(neg))
        )

    return sampled


def normalised_graph(adjacency):
    """``D^-1/2 (A + I) D^-1/2`` as a torch sparse matrix."""
    return _to_torch(_normalise(adjacency + sp.eye(adjacency.shape[0])))


def row_normalised(features):
    """Features with each row summing to one, ready for :func:`multiply`."""
    features = sp.csr_matrix(features, dtype=np.float32)
    sums = np.asarray(features.sum(axis=1)).ravel()
    return as_input(sp.diags(1 / np.where(sums == 0, 1, sums)) @ features)


def as_input(features):
    """A sparse or a dense torch matrix, whichever is faster to multiply by."""
    features = sp.csr_matrix(features, dtype=np.float32)
    if features.nnz > 0.03 * np.prod(features.shape):
        return torch.as_tensor(features.toarray())
    return _to_torch(features)


def multiply(matrix, weight):
    return torch.sparse.mm(matrix, weight) if matrix.is_sparse else matrix @ weight


def _normalise(adjacency):
    scale = sp.diags(1 / np.sqrt(np.asarray(adjacency.sum(axis=1)).ravel()))
    return scale @ adjacency @ scale


def _to_torch(matrix):
    matrix = matrix.tocoo()
    indices = torch.as_tensor(np.vstack((matrix.row, matrix.col)), dtype=torch.long)
    values = torch.as_tensor(matrix.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, matrix.shape, check_invariants=False).coalesce()
