"""GALA (Park et al., 2019): a graph autoencoder with a symmetric convolutional decoder.

The encoder smooths with ``D~^-1/2 (I + A) D~^-1/2``, the decoder sharpens with
``D^^-1/2 (2I - A) D^^-1/2`` and restores the features. The paper's layer widths are in a
supplement that was not available, so the widths here are a choice. It trains "until
convergence"; at its step size of 1e-4 clustering was still improving after 500 steps on Cora.
"""

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from graphcca.gae import _to_torch, as_input, multiply, normalised_graph


def gala(
    adjacency,
    features,
    seed,
    widths=(256, 128),
    learning_rate=1e-4,
    epochs=2000,
    link_weight=0.0,
    apply=None,
):
    """Return the codes ``(num_nodes, widths[-1])``.

    ``link_weight`` adds the graph-autoencoder link loss the paper uses for link prediction.
    ``apply`` is ``(adjacency, features)`` of a graph to encode with the trained weights instead.
    """
    torch.manual_seed(seed)
    num_nodes = adjacency.shape[0]
    smooth = normalised_graph(adjacency)
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    scale = sp.diags(1 / np.sqrt(degrees + 2))
    sharpen = _to_torch(scale @ (2 * sp.eye(num_nodes) - adjacency) @ scale)
    dense = features.toarray() if sp.issparse(features) else np.asarray(features)
    inputs = torch.as_tensor(dense, dtype=torch.float32)

    sizes = [inputs.shape[1], *widths]
    layers = [
        *zip(sizes[:-1], sizes[1:], strict=True),
        *zip(sizes[::-1][:-1], sizes[::-1][1:], strict=True),
    ]
    weights = [nn.Parameter(nn.init.xavier_uniform_(torch.empty(a, b))) for a, b in layers]
    optimizer = torch.optim.Adam(weights, lr=learning_rate)
    edges = torch.as_tensor(np.column_stack(sp.triu(adjacency, k=1).nonzero()))

    words = as_input(features)

    def encode():
        hidden = torch.relu(torch.sparse.mm(smooth, multiply(words, weights[0])))
        for weight in weights[1 : len(widths)]:
            hidden = torch.relu(torch.sparse.mm(smooth, hidden @ weight))
        return hidden

    for _ in range(epochs):
        optimizer.zero_grad()
        codes = encode()
        hidden = codes
        for weight in weights[len(widths) :]:
            hidden = torch.relu(torch.sparse.mm(sharpen, hidden @ weight))
        loss = 0.5 * ((inputs - hidden) ** 2).sum()
        if link_weight:
            negatives = torch.randint(num_nodes, edges.shape)
            softplus = nn.functional.softplus
            positive = (codes[edges[:, 0]] * codes[edges[:, 1]]).sum(1)
            negative = (codes[negatives[:, 0]] * codes[negatives[:, 1]]).sum(1)
            link = softplus(-positive).mean() + softplus(negative).mean()
            loss = loss + link_weight * link
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        if apply is not None:
            smooth, words = normalised_graph(apply[0]), as_input(apply[1])
        return encode().numpy()
