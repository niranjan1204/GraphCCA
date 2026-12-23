"""Deep Graph Infomax (Velickovic et al., 2019), with its one-layer GCN encoder."""

import numpy as np
import torch
from torch import nn

from graphcca.gae import multiply, normalised_graph, row_normalised


def dgi(adjacency, features, seed, dim=512, learning_rate=1e-3, patience=20, epochs=2000):
    """Train the encoder to tell node summaries of the real graph from shuffled features."""
    torch.manual_seed(seed)
    graph = normalised_graph(adjacency)
    inputs = row_normalised(features)
    num_nodes = adjacency.shape[0]
    weight = nn.Parameter(nn.init.xavier_uniform_(torch.empty(features.shape[1], dim)))
    bias = nn.Parameter(torch.zeros(dim))
    activation = nn.PReLU()
    bilinear = nn.Parameter(nn.init.xavier_uniform_(torch.empty(dim, dim)))
    optimizer = torch.optim.Adam([weight, bias, bilinear, *activation.parameters()], learning_rate)
    target = torch.cat((torch.ones(num_nodes), torch.zeros(num_nodes)))

    def encode(projected):
        return activation(torch.sparse.mm(graph, projected) + bias)

    best, stale, state = np.inf, 0, None
    for _ in range(epochs):
        optimizer.zero_grad()
        projected = multiply(inputs, weight)
        real = encode(projected)
        # Shuffling the input rows is the same as shuffling their projections.
        fake = encode(projected[torch.randperm(num_nodes)])
        summary = bilinear @ torch.sigmoid(real.mean(dim=0))
        logits = torch.cat((real @ summary, fake @ summary))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
        loss.backward()
        if loss.item() < best:
            best, stale = loss.item(), 0
            state = real.detach().numpy().copy()
        else:
            stale += 1
            if stale == patience:
                break
        optimizer.step()
    return state
