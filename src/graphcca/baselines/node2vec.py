"""node2vec (Grover and Leskovec, 2016): second-order random walks fed to skip-gram."""

import numpy as np
from gensim.models import Word2Vec


def biased_walks(adjacency, walks_per_node, walk_length, p, q, rng):
    """Walks as an ``(walks, walk_length)`` array; a walk from an isolated node holds ``-1``.

    A step back to the previous node has weight ``1/p``, one to a neighbour of the previous
    node weight 1 and any other weight ``1/q``. All walks move together and each step is drawn
    by rejection from the uniform choice.
    """
    adjacency = adjacency.tocsr().sorted_indices()
    num_nodes = adjacency.shape[0]
    indptr, indices = adjacency.indptr, adjacency.indices
    degrees = np.diff(indptr)
    rows = np.repeat(np.arange(num_nodes), degrees)
    edges = rows.astype(np.int64) * num_nodes + indices  # sorted, for membership tests

    starts = np.concatenate([rng.permutation(num_nodes) for _ in range(walks_per_node)])
    walks = np.full((len(starts), walk_length), -1, dtype=np.int64)
    walks[:, 0] = starts
    moving = np.flatnonzero(degrees[starts] > 0)
    weights = np.array([1 / p, 1.0, 1 / q])
    weights /= weights.max()

    def draw(nodes):
        return indices[indptr[nodes] + (rng.random(len(nodes)) * degrees[nodes]).astype(np.int64)]

    for step in range(1, walk_length):
        current = walks[moving, step - 1]
        chosen = draw(current)
        if step > 1:
            previous = walks[moving, step - 2]
            pending = np.arange(len(moving))
            while len(pending):
                keys = previous[pending] * num_nodes + chosen[pending]
                found = edges[np.minimum(np.searchsorted(edges, keys), len(edges) - 1)] == keys
                kind = np.where(chosen[pending] == previous[pending], 0, np.where(found, 1, 2))
                pending = pending[rng.random(len(pending)) >= weights[kind]]
                chosen[pending] = draw(current[pending])
        walks[moving, step] = chosen
    return walks


def node2vec(
    adjacency, seed, p=1.0, q=1.0, dim=128, walks_per_node=10, walk_length=80, window=10, epochs=1
):
    """``(num_nodes, dim)``. With ``p = q = 1`` this is DeepWalk trained by negative sampling."""
    rng = np.random.default_rng(seed)
    walks = biased_walks(adjacency, walks_per_node, walk_length, p, q, rng)
    sentences = [[str(node) for node in walk if node >= 0] for walk in walks.tolist()]
    model = Word2Vec(
        sentences,
        vector_size=dim,
        window=window,
        epochs=epochs,
        min_count=1,
        seed=seed,
        workers=1,
        sg=1,
    )
    return np.stack([model.wv[str(node)] for node in range(adjacency.shape[0])])
