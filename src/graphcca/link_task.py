"""Task 1: predict held-out links between known nodes.

Each method is reported twice: "unsupervised" compares two nodes' vectors directly, "trained"
may also fit a link predictor on the training edges. The settings and the scorer behind each
cell are the ones with the best validation AUC for that kind of negative pair.
"""

import numpy as np

from graphcca.embeddings import build_views, describe_dimensions
from graphcca.link_prediction import (
    NEGATIVES,
    adamic_adar_scorer,
    evaluate,
    fit_scorer,
    is_trained,
    scorer_grid,
)
from graphcca.methods import UNTRAINED, Embedder, grid
from graphcca.splits import split_edges

MODES = ("unsupervised", "trained")


def prepare(config, adjacency, features, seed):
    split = split_edges(
        adjacency, config.test_fraction, config.val_fraction, np.random.default_rng(seed)
    )
    views = build_views(config, split.train_adjacency, features, seed, hard_pairs=split.train_hard)
    return split, Embedder(config, views, split, seed)


def validate(config, adjacency, features, seed):
    """Return the validation AUC of every method, setting and scorer."""
    split, embed = prepare(config, adjacency, features, seed)
    records = []
    for method, choices in grid(config).items():
        for settings in choices:
            embedding = embed(method, settings)
            for scorer in scorer_grid(config, method):
                if method in UNTRAINED and is_trained(scorer):
                    continue
                fitted = _fit(config, scorer, embedding, split, seed)
                records.append(
                    {
                        "method": method,
                        "settings": settings,
                        "scorer": scorer,
                        "val": {kind: fitted[kind][0] for kind in NEGATIVES},
                    }
                )
    return records


def test(config, adjacency, features, seed, chosen):
    """Return ``({mode: {method: {negatives: metrics}}}, cca_description)``.

    ``chosen[method][mode][negatives]`` holds the ``settings`` and ``scorer`` to use.
    """
    split, embed = prepare(config, adjacency, features, seed)
    held_out = {"uniform": split.test_neg, "two_hop": split.test_hard}
    results = {mode: {} for mode in MODES}
    fitted = {}
    for method, modes in chosen.items():
        for mode, by_kind in modes.items():
            for kind, choice in by_kind.items():
                key = (method, *_key(choice))
                if key not in fitted:
                    embedding = embed(method, choice["settings"])
                    fitted[key] = _fit(config, choice["scorer"], embedding, split, seed)
                score = fitted[key][kind][1]
                row = results[mode].setdefault(method, {})
                row[kind] = evaluate(split.test_pos, held_out[kind], score)
    heuristic = adamic_adar_scorer(split.train_adjacency)
    results["unsupervised"]["adamic_adar"] = {
        kind: evaluate(split.test_pos, pairs, heuristic) for kind, pairs in held_out.items()
    }
    latent_dim = chosen["graphcca"]["unsupervised"]["uniform"]["settings"]["latent_dim"]
    return results, describe_dimensions(embed.cca(latent_dim))


def _fit(config, scorer, embedding, split, seed):
    return fit_scorer(
        scorer, embedding, split, config.predictor_epochs, config.predictor_batch, seed
    )


def _key(choice):
    return (str(sorted(choice["settings"].items())), str(sorted(choice["scorer"].items())))
