"""Autoencoder that compresses the bag-of-words node features (the side information)."""

import math

import numpy as np
import torch
from torch import nn

from graphcca.link_loss import LinkLoss


def tfidf(features, fit_on=None):
    """Weight a dense count matrix by inverse document frequency, one unit vector per row.

    ``fit_on`` limits the document frequencies to those rows.
    """
    counts = np.asarray(features, dtype=np.float32)
    fitted = counts if fit_on is None else counts[fit_on]
    idf = np.log((1 + len(fitted)) / (1 + (fitted > 0).sum(axis=0))) + 1
    weighted = counts * idf.astype(np.float32)
    norms = np.linalg.norm(weighted, axis=1, keepdims=True)
    return weighted / np.where(norms == 0, 1, norms)


def compress_features(
    inputs,
    dim,
    epochs,
    batch_size,
    noise=0.5,
    hidden=0,
    learning_rate=3e-3,
    fit_on=None,
    links=None,
):
    """Train a denoising autoencoder and return the ``(num_nodes, dim)`` bottleneck.

    A random fraction ``noise`` of the input words is dropped and the decoder has to restore the
    full vector, judged by cosine distance, which ignores the length of a document. ``hidden``
    adds a tanh layer of that width on each side; zero keeps encoder and decoder linear.
    ``fit_on`` limits training to those rows; every row is still encoded.

    ``links`` is ``(edges, hard_pairs, weight, hard_fraction)``: with a positive weight, the
    codes of linked rows are also trained to be more alike than those of unlinked rows.
    """
    inputs = torch.as_tensor(np.asarray(inputs), dtype=torch.float32)
    inputs = inputs * math.sqrt(inputs.numel()) / inputs.norm()
    width = inputs.shape[1]
    if hidden:
        encoder = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, dim))
        decoder = nn.Sequential(
            nn.Tanh(), nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, width)
        )
    else:
        encoder, decoder = nn.Linear(width, dim), nn.Linear(dim, width)
    model = nn.Sequential(encoder, decoder)
    link_loss = LinkLoss.build(links, len(inputs), batch_size, fit_on)
    parameters = list(model.parameters())
    if link_loss:
        parameters += list(link_loss.parameters())
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)

    training = inputs if fit_on is None else inputs[torch.as_tensor(fit_on)]
    for _ in range(epochs):
        for batch in torch.randperm(len(training)).split(batch_size):
            clean = training[batch]
            corrupted = clean * (torch.rand_like(clean) >= noise) / (1 - noise)
            optimizer.zero_grad()
            distance = 1 - nn.functional.cosine_similarity(model(corrupted), clean)
            loss = distance.mean()
            if link_loss:
                loss = loss + link_loss(lambda nodes: encoder(inputs[nodes]))
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        return encoder(inputs).numpy()
