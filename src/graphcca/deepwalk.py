"""DeepWalk node embeddings: uniform random walks fed to word2vec (CBOW or skip-gram)."""

import numpy as np
import torch
from gensim.models import Word2Vec
from torch import nn

from graphcca.link_loss import LinkLoss

NEGATIVE_SAMPLES = 5
NOISE_POOL = 512


def random_walks(adjacency, walks_per_node, walk_length, rng):
    """Return walks as lists of node ids. A walk from an isolated node has length one."""
    neighbours = np.split(adjacency.indices, adjacency.indptr[1:-1])
    walks = []
    for _ in range(walks_per_node):
        for start in range(adjacency.shape[0]):
            walk = [start]
            draws = rng.random(walk_length - 1)
            for draw in draws:
                options = neighbours[walk[-1]]
                if len(options) == 0:
                    break
                walk.append(int(options[int(draw * len(options))]))
            walks.append(walk)
    return walks


def deepwalk(
    adjacency, dim, walks_per_node, walk_length, epochs, rng, seed, window=5, skip_gram=False
):
    """Return an ``(num_nodes, dim)`` embedding learned from the graph structure alone."""
    walks = random_walks(adjacency, walks_per_node, walk_length, rng)
    sentences = [[str(node) for node in walk] for walk in walks]
    model = Word2Vec(
        sentences,
        vector_size=dim,
        window=window,
        epochs=epochs,
        min_count=1,
        seed=seed,
        workers=1,
        sg=int(skip_gram),
    )
    return np.stack([model.wv[str(node)] for node in range(adjacency.shape[0])])


def linked_deepwalk(
    adjacency,
    dim,
    walks_per_node,
    walk_length,
    rng,
    seed,
    links,
    window=10,
    steps=300,
    batch=8192,
    learning_rate=0.001,
):
    """DeepWalk trained on the walks and on the citation links at once.

    gensim takes no second loss, so it first trains plain skip-gram on the walks. Its vectors
    are then trained further in torch on the same walk loss plus
    :class:`~graphcca.link_loss.LinkLoss`. As in word2vec, a node with no edge keeps its small
    random start.
    """
    torch.manual_seed(seed)
    walks = random_walks(adjacency, walks_per_node, walk_length, rng)
    model = Word2Vec(
        [[str(node) for node in walk] for walk in walks],
        vector_size=dim,
        window=window,
        epochs=1,
        min_count=1,
        seed=seed,
        workers=1,
        sg=1,
        negative=NEGATIVE_SAMPLES,
    )
    num_nodes = adjacency.shape[0]
    order = [model.wv.key_to_index[str(node)] for node in range(num_nodes)]
    lengths = np.array([len(w) for w in walks])
    tokens = np.concatenate([np.asarray(w, dtype=np.int64) for w in walks])
    ends = np.repeat(np.cumsum(lengths), lengths)
    starts = ends - np.repeat(lengths, lengths)
    centres = np.flatnonzero(np.repeat(lengths, lengths) > 1)
    frequency = np.bincount(tokens[centres], minlength=num_nodes) ** 0.75
    frequency = torch.as_tensor(np.cumsum(frequency) / frequency.sum())

    inputs = nn.Parameter(torch.as_tensor(model.wv.vectors[order].copy()))
    outputs = nn.Parameter(torch.as_tensor(model.syn1neg[order].copy()))
    link_loss = LinkLoss.build(links, num_nodes, batch // 8)
    parameters = [inputs, outputs, *(link_loss.parameters() if link_loss else ())]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    softplus = nn.functional.softplus
    for _ in range(steps if len(centres) else 0):
        position = centres[rng.integers(len(centres), size=batch)]
        # A random reach up to the window, so near neighbours are drawn more often.
        offset = rng.integers(1, rng.integers(1, window + 1, size=batch) + 1)
        other = position + offset * rng.choice((-1, 1), size=batch)
        other = np.where(
            (other < starts[position]) | (other >= ends[position]), 2 * position - other, other
        )
        inside = (other >= starts[position]) & (other < ends[position])
        centre = inputs[torch.as_tensor(tokens[position[inside]])]
        context = outputs[torch.as_tensor(tokens[other[inside]])]
        # One shared pool of noise nodes per batch, weighted as NEGATIVE_SAMPLES per pair.
        drawn = torch.searchsorted(frequency, torch.rand(NOISE_POOL, dtype=torch.float64))
        noise = outputs[drawn.clamp(max=num_nodes - 1)]
        loss = softplus(-(centre * context).sum(dim=1)).mean()
        loss = loss + NEGATIVE_SAMPLES * softplus(centre @ noise.T).mean()
        if link_loss:
            loss = loss + link_loss(lambda nodes: inputs[nodes])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return inputs.detach().numpy().copy()


def citation_deepwalk(adjacency, dim, seed, links):
    """:func:`linked_deepwalk` with the walks of the published DeepWalk setting."""
    rng = np.random.default_rng(seed)
    return linked_deepwalk(adjacency, dim, 10, 80, rng, seed, links)
