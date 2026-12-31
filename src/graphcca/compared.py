"""The published and citation-trained baselines, run on the same splits as GraphCCA.

Each has a small grid of settings that is tried on the validation data of the tuning seeds, and
each task's choice is made the same way as for the methods in :mod:`graphcca.methods`. For the
link task they also get the same pair scorers, trained and untrained.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from graphcca import clustering, node_task
from graphcca.autoencoder import compress_features, tfidf
from graphcca.baselines.dgi import dgi
from graphcca.baselines.gala import gala
from graphcca.baselines.graph2gauss import energy_scorer, graph2gauss
from graphcca.baselines.node2vec import node2vec
from graphcca.baselines.tadw import tadw
from graphcca.deepwalk import citation_deepwalk
from graphcca.embeddings import unit_rows
from graphcca.gae import graph_autoencoder
from graphcca.link_prediction import (
    NEGATIVES,
    cosine_scorer,
    dot_scorer,
    evaluate,
    fit_scorer,
    is_trained,
    scorer_grid,
)
from graphcca.new_node_task import split_nodes
from graphcca.splits import EdgeSplit, adjacency_from_edges, link_pairs, split_edges

# Methods that need the links of a paper to place it, so cannot take a new one.
NEEDS_LINKS = ("gae (links)", "node2vec", "deepwalk + words", "deepwalk + links")
METHODS = (
    "gae (links)",
    "gae (links + words)",
    "vgae (links + words)",
    "arga",
    "arvga",
    "dgi",
    "gala",
    "graph2gauss",
    "tadw",
    "node2vec",
    "deepwalk + words",
    "deepwalk + links",
    "autoencoder + links",
)
# Their decoder ranks a pair by the inner product.
INNER_PRODUCT = (
    "gae (links)",
    "gae (links + words)",
    "vgae (links + words)",
    "arga",
    "arvga",
    "gala",
)


def methods(task):
    return [m for m in METHODS if task != "new_nodes" or m not in NEEDS_LINKS]


def _combine(**values):
    return [dict(zip(values, chosen, strict=True)) for chosen in product(*values.values())]


def grid(config, method, task):
    """The settings tried for ``method``."""
    large = config.dataset == "pubmed"
    sizes = config.search["gae_size"]
    if method == "gae (links)":
        return [{"hidden": h, "dim": d} for h, d in sizes]
    if method in ("gae (links + words)", "vgae (links + words)"):
        return [
            {"hidden": h, "dim": d, "input": i}
            for (h, d), i in product(sizes[:2], ("words", "tf-idf"))
        ]
    if method in ("arga", "arvga"):
        return [{"hidden": h, "dim": d} for h, d in sizes[:1]]  # the paper's size; slow to train
    if method == "dgi":
        return _combine(dim=[256] if large else [256, 512])
    if method == "gala":
        weights = {"links": [1e3, 1e4], "classification": [0.0], "new_nodes": [0.0, 1e4]}
        return _combine(link_weight=weights[task])
    if method == "graph2gauss":
        return _combine(hops=[1, 2, 3])
    if method == "tadw":
        return _combine(dim=[80, 160], penalty=[0.2, 1.0])
    if method == "node2vec":
        return [{"p": p, "q": q} for p, q in ((1, 1), (0.25, 0.25), (4, 0.25), (4, 1), (4, 4))]
    if method == "deepwalk + words":
        return _combine(weight=[0.5, 1.0, 2.0])
    if method == "deepwalk + links":
        return _combine(dim=[128] if large else [50, 128], hard_fraction=[0.0, 0.5])
    return _combine(dim=[64, 128], weight=[0.5, 1.0, 2.0], hard_fraction=[0.0, 0.5])


@dataclass(frozen=True)
class Data:
    """What a method may learn from.

    ``adjacency`` covers every node and holds each edge that may be seen. ``split`` divides the
    edges among the ``nodes`` that are trained on (all of them if ``None``) into training and
    validation, in the numbering of those nodes.
    """

    words: np.ndarray
    adjacency: object
    split: EdgeSplit
    nodes: np.ndarray | None = None

    @property
    def weighted(self):
        return tfidf(self.words, self.nodes)


def embed(config, method, settings, data, seed):
    """Return ``(vectors of every node, {name: scorer of pairs that the method brings})``."""
    torch.manual_seed(seed)
    nodes, split = data.nodes, data.split
    trained = slice(None) if nodes is None else nodes

    def inputs(kind):
        """``(features of the trained nodes, what to encode afterwards)``."""
        features = data.words if kind == "words" else data.weighted
        return features[trained], None if nodes is None else (data.adjacency, features)

    extra = {}
    if method.startswith(("gae", "vgae", "arga", "arvga")):
        variational = method.startswith(("vgae", "arvga"))
        adversarial = method.startswith("ar")
        features, apply = (None, None)
        if method != "gae (links)":
            features, apply = inputs(settings.get("input", "words"))
        epochs = 1000 if variational else (200 if adversarial else 300)
        if adversarial and config.dataset == "pubmed":
            epochs = 500
        vectors = graph_autoencoder(
            split,
            features,
            variational,
            settings["hidden"],
            settings["dim"],
            epochs=epochs,
            adversarial=adversarial,
            learning_rate=0.001 if adversarial else 0.01,
            apply=apply,
        )
    elif method == "dgi":
        features, apply = inputs("words")
        vectors = dgi(split.train_adjacency, features, seed, settings["dim"], apply=apply)
    elif method == "gala":
        features, apply = inputs("words")
        vectors = gala(
            split.train_adjacency,
            features,
            seed,
            link_weight=settings["link_weight"],
            epochs=500,
            apply=apply,
        )
    elif method == "graph2gauss":
        vectors, extra = _graph2gauss(settings, data, seed)
    elif method == "tadw":
        features, apply = inputs("tf-idf")
        structure, text = tadw(
            data.adjacency[trained][:, trained],
            features,
            seed,
            settings["dim"],
            settings["penalty"],
            apply=None if apply is None else apply[1],
        )
        # A new paper has no structure part, so it is matched on the text part alone.
        vectors = text if nodes is not None else np.hstack((structure, text))
    elif method == "node2vec":
        vectors = node2vec(data.adjacency, seed, settings["p"], settings["q"])
    elif method == "deepwalk + words":
        links = node2vec(data.adjacency, seed)  # DeepWalk at its paper's setting
        vectors = np.hstack((unit_rows(links), settings["weight"] * unit_rows(data.weighted)))
    else:
        edges, hard = link_pairs(data.adjacency)
        if method == "deepwalk + links":
            vectors = citation_deepwalk(
                data.adjacency, settings["dim"], seed, (edges, hard, 1.0, settings["hard_fraction"])
            )
        else:
            torch.manual_seed(seed)
            vectors = compress_features(
                data.weighted,
                settings["dim"],
                config.autoencoder_epochs,
                config.autoencoder_batch_size,
                noise=config.text_noise,
                hidden=config.text_hidden,
                fit_on=data.nodes,
                links=(edges, hard, settings["weight"], settings["hard_fraction"]),
            )
    return vectors, extra


def _graph2gauss(settings, data, seed):
    split, nodes, num_nodes = data.split, data.nodes, len(data.words)
    ids = np.arange(num_nodes) if nodes is None else nodes
    mean, variance = graph2gauss(
        adjacency_from_edges(ids[split.train_pos], num_nodes),
        data.words,
        seed,
        max_hops=settings["hops"],
        validation=(ids[split.val_pos], ids[split.val_neg]),
        hidden_nodes=np.setdiff1d(np.arange(num_nodes), ids),
    )
    return mean, {"energy": energy_scorer(mean, variance)}


def scorers(config, method, task):
    """The ways of scoring a pair that are tried for ``method``."""
    own = []
    if method in INNER_PRODUCT:
        own = [{"kind": "dot"}]
    elif method == "graph2gauss":
        own = [{"kind": "energy"}]
    if task == "new_nodes":
        return [{"kind": "cosine"}, *own]
    return [*scorer_grid(config, ""), *own]


def _scorer(config, scorer, vectors, extra, split, seed):
    """``{negatives: (validation AUC, score function)}``."""
    if is_trained(scorer):
        return fit_scorer(
            scorer, vectors, split, config.predictor_epochs, config.predictor_batch, seed
        )
    build = {"cosine": cosine_scorer, "dot": dot_scorer}
    score = extra[scorer["kind"]] if scorer["kind"] in extra else build[scorer["kind"]](vectors)
    return {
        kind: (evaluate(split.val_pos, negatives, score)["auc"], score)
        for kind, negatives in (("uniform", split.val_neg), ("two_hop", split.val_hard))
    }


def _link_data(config, adjacency, words, seed):
    split = split_edges(
        adjacency, config.test_fraction, config.val_fraction, np.random.default_rng(seed)
    )
    return Data(words, split.train_adjacency, split)


def _node_data(config, adjacency, words, seed):
    split = split_edges(adjacency, 0.0, config.val_fraction, np.random.default_rng(seed))
    return Data(words, adjacency, split)


def _new_node_data(config, nodes, words, seed):
    """Train on the graph among the papers that ``nodes`` leaves known."""
    known = nodes.known
    among = nodes.known_adjacency[known][:, known]
    split = split_edges(among, 0.0, config.val_fraction, np.random.default_rng(seed))
    return Data(words, nodes.known_adjacency, split, known)


def _test_nodes(config, adjacency, seed):
    return split_nodes(adjacency, config.test_fraction, np.random.default_rng(seed))


def validate(config, adjacency, words, labels, task, method, settings, seed):
    """Records in the form :mod:`graphcca.tuning` selects from."""
    if task == "links":
        data = _link_data(config, adjacency, words, seed)
        vectors, extra = embed(config, method, settings, data, seed)
        records = []
        for scorer in scorers(config, method, task):
            fitted = _scorer(config, scorer, vectors, extra, data.split, seed)
            values = {kind: fitted[kind][0] for kind in NEGATIVES}
            records.append(
                {"method": method, "settings": settings, "scorer": scorer, "val": values}
            )
        return records
    if task == "new_nodes":
        test_new = _test_nodes(config, adjacency, seed).new
        nodes = split_nodes(
            adjacency, config.test_fraction, np.random.default_rng(seed + 1), test_new
        )
        data = _new_node_data(config, nodes, words, seed)
        vectors, extra = embed(config, method, settings, data, seed)
        records = []
        for scorer in scorers(config, method, task):
            score = extra.get(scorer["kind"]) or (
                dot_scorer(vectors) if scorer["kind"] == "dot" else cosine_scorer(vectors)
            )
            values = {
                kind: evaluate(nodes.positives, getattr(nodes, kind), score)["auc"]
                for kind in NEGATIVES
            }
            records.append(
                {"method": method, "settings": settings | {"scorer": scorer["kind"]}, "val": values}
            )
        return records
    data = _node_data(config, adjacency, words, seed)
    vectors, _ = embed(config, method, settings, data, seed)
    value = node_task.accuracy(vectors, labels)[0]
    return [{"method": method, "settings": settings, "val": value}]


def test(config, adjacency, words, labels, task, method, chosen, seed):
    """Score the chosen settings on one test split.

    ``chosen`` is this method's entry from the selection functions of :mod:`graphcca.tuning`.
    """
    built = {}

    def vectors_for(settings, data):
        key = str(sorted((k, v) for k, v in settings.items() if k != "scorer"))
        if key not in built:
            built[key] = embed(config, method, settings, data, seed)
        return built[key]

    if task == "links":
        data = _link_data(config, adjacency, words, seed)
        held_out = {"uniform": data.split.test_neg, "two_hop": data.split.test_hard}
        results, fitted = {}, {}
        for mode, by_kind in chosen.items():
            for kind, choice in by_kind.items():
                key = str((sorted(choice["settings"].items()), sorted(choice["scorer"].items())))
                if key not in fitted:
                    vectors, extra = vectors_for(choice["settings"], data)
                    fitted[key] = _scorer(
                        config, choice["scorer"], vectors, extra, data.split, seed
                    )
                score = fitted[key][kind][1]
                row = results.setdefault(mode, {})
                row[kind] = evaluate(data.split.test_pos, held_out[kind], score)
        return results
    if task == "new_nodes":
        nodes = _test_nodes(config, adjacency, seed)
        data = _new_node_data(config, nodes, words, seed)
        results = {}
        for kind, settings in chosen.items():
            vectors, extra = vectors_for(settings, data)
            score = extra.get(settings["scorer"]) or (
                dot_scorer(vectors) if settings["scorer"] == "dot" else cosine_scorer(vectors)
            )
            results[kind] = evaluate(nodes.positives, getattr(nodes, kind), score)
        return results
    data = _node_data(config, adjacency, words, seed)
    vectors, _ = embed(config, method, chosen, data, seed)
    return classify_and_cluster(vectors, labels, seed)


def classify_and_cluster(vectors, labels, seed):
    """Test accuracy of the classifier, and k-means on the unit vectors against the topics."""
    result = {"classification": node_task.accuracy(vectors, labels)[1]}
    return result | clustering.cluster(unit_rows(vectors), labels.classes, seed)
