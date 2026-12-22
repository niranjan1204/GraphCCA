"""Task 3: classify papers by topic from their embedding."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from graphcca.embeddings import build_views, unit_rows
from graphcca.methods import Embedder, grid
from graphcca.splits import split_edges

REGULARISATION = (0.01, 0.1, 1.0, 10.0, 100.0)


def accuracy(embedding, labels):
    """Return ``(validation, test)`` accuracy of logistic regression on the standard split.

    ``C`` is chosen on the validation nodes.
    """
    unit = unit_rows(embedding)
    models = [
        LogisticRegression(C=c, max_iter=2000).fit(unit[labels.train], labels.classes[labels.train])
        for c in REGULARISATION
    ]
    scores = [m.score(unit[labels.val], labels.classes[labels.val]) for m in models]
    best = models[int(np.argmax(scores))]
    return float(max(scores)), float(best.score(unit[labels.test], labels.classes[labels.test]))


def _embedder(config, adjacency, features, seed):
    """Embeddings are learned without any label, from every node and nearly every edge."""
    views = build_views(config, adjacency, features, seed)
    split = split_edges(adjacency, 0.0, config.val_fraction, np.random.default_rng(seed))
    return Embedder(config, views, split, seed)


def validate(config, adjacency, features, labels, seed):
    embed = _embedder(config, adjacency, features, seed)
    return [
        {"method": method, "settings": s, "val": accuracy(embed(method, s), labels)[0]}
        for method, choices in grid(config).items()
        for s in choices
    ]


def test(config, adjacency, features, labels, seed, chosen):
    """Return ``{method: test accuracy}``; ``chosen[method]`` are that method's settings."""
    embed = _embedder(config, adjacency, features, seed)
    return {method: accuracy(embed(method, s), labels)[1] for method, s in chosen.items()}
