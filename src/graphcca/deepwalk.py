"""DeepWalk node embeddings: uniform random walks fed to word2vec (CBOW or skip-gram)."""

import numpy as np
from gensim.models import Word2Vec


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
