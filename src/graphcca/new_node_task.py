"""Task 2: predict the links of new papers from their text alone."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge

from graphcca.embeddings import (
    build_views,
    fit_cca,
    fit_shared,
    link_confidence,
    shared_dims,
    unit_rows,
)
from graphcca.link_prediction import NEGATIVES, cosine_scorer, evaluate
from graphcca.splits import adjacency_from_edges


@dataclass(frozen=True)
class NewNodeSplit:
    """Pairs are ``(new node, known node)``."""

    new: np.ndarray
    known: np.ndarray
    positives: np.ndarray
    uniform: np.ndarray
    two_hop: np.ndarray
    known_adjacency: sp.csr_matrix  # no edge touches a new node


def split_nodes(adjacency, fraction, rng, excluded=()):
    """Choose ``fraction`` of the nodes as new. ``excluded`` nodes are neither new nor known."""
    num_nodes = adjacency.shape[0]
    available = np.setdiff1d(np.arange(num_nodes), excluded)
    new = rng.choice(available, size=int(len(available) * fraction), replace=False)
    is_new = np.zeros(num_nodes, dtype=bool)
    is_new[new] = True
    is_known = np.zeros(num_nodes, dtype=bool)
    is_known[available] = True
    is_known[new] = False
    known = np.flatnonzero(is_known)

    coo = adjacency.tocoo()
    crossing = is_new[coo.row] & is_known[coo.col]
    positives = np.column_stack((coo.row[crossing], coo.col[crossing]))
    old = is_known[coo.row] & is_known[coo.col] & (coo.row < coo.col)
    known_adjacency = adjacency_from_edges(np.column_stack((coo.row[old], coo.col[old])), num_nodes)

    linked = adjacency.astype(bool).tocsr()
    two_steps = (linked @ linked).tocsr()
    uniform, hard = [], []
    for node, _ in positives:
        neighbours = set(linked[node].indices)
        while (other := int(rng.choice(known))) in neighbours:
            pass
        uniform.append((node, other))
        near = [v for v in two_steps[node].indices if is_known[v] and v not in neighbours]
        hard.append((node, int(rng.choice(near)) if near else other))
    return NewNodeSplit(new, known, positives, np.array(uniform), np.array(hard), known_adjacency)


def grid(config):
    search = config.search
    narrower = min(config.text_dim, config.node_dim)
    widest = shared_dims(config, narrower)[-1]
    imputed = [
        {"ridge_alpha": a, "link_weight": w, "trust": t}
        for a, w, t in product(
            search["ridge_alpha"], search["new_concat_weight"], search["link_trust"]
        )
    ]
    shared = [
        {"latent_dim": widest, "weight": w, "trust": t}
        for w, t in product(search["cca_weight"], search["link_trust"])
    ]
    with_text = [s | {"text_weight": t} for s, t in product(shared, search["new_text_weight"]) if t]
    default = {"ridge_alpha": 1.0, "link_weight": 1.0, "trust": 1.0}
    return {
        "words": [{}],
        "tf-idf words": [{}],
        "text autoencoder": [{}],
        "concat, links imputed from text": imputed,
        "graphcca": [{"latent_dim": k} for k in search["latent_dim"]],
        "graphcca + text": [
            {"latent_dim": k, "text_weight": w}
            for k, w in product(search["latent_dim"], search["new_text_weight"])
            if w
        ],
        "graphcca shared": shared,
        "graphcca shared + text": with_text,
        "linked autoencoder": [{}],
        "linked concat, links imputed from text": imputed,
        "linked graphcca shared": shared,
        "linked graphcca shared + text": with_text,
        "default concat, links imputed from text": [default],
        "default graphcca shared + text": [
            {"latent_dim": widest, "weight": "agreement", "trust": 1.0, "text_weight": 1.0}
        ],
    }


def _test_split(config, adjacency, seed):
    return split_nodes(adjacency, config.test_fraction, np.random.default_rng(seed))


def _scores(config, split, features, seed, choices):
    """Yield ``(method, settings, score function)``. Nothing is trained on the new nodes."""
    both = build_views(config, split.known_adjacency, features, seed, fit_on=split.known)
    new, known = split.new, split.known
    spaces, shared_models = {}, {}

    def shared_space(views, linked, latent_dim, weight, trust):
        confidence = link_confidence(views.degrees, trust)
        if (linked, latent_dim, trust) not in shared_models:
            shared_models[linked, latent_dim, trust] = fit_shared(
                config,
                views.text[known],
                views.links[known],
                latent_dim,
                None if confidence is None else confidence[known],
            )
        model = shared_models[linked, latent_dim, trust]
        embedding = np.zeros((len(views.text), latent_dim))
        embedding[known] = model.embed(
            views.text[known],
            views.links[known],
            weight,
            None if confidence is None else confidence[known],
        )
        embedding[new] = model.embed(views.text[new], weight=weight)
        return embedding

    def joint_space(latent_dim):
        if latent_dim not in spaces:
            model = fit_cca(config, both.text[known], both.links[known], latent_dim)
            embedding = np.zeros((len(both.text), latent_dim))
            embedding[known] = model.latent
            embedding[new] = model.infer(0, both.text[new])
            spaces[latent_dim] = embedding
        return spaces[latent_dim]

    for method, settings in choices:
        base = method.removeprefix("default ")
        linked = base.startswith("linked ")
        base = base.removeprefix("linked ")
        views = both.linked() if linked else both
        content = unit_rows(views.text)
        if base == "words":
            embedding = views.words
        elif base == "tf-idf words":
            embedding = views.tfidf
        elif base in ("text autoencoder", "autoencoder"):
            embedding = views.text
        elif base.startswith("concat"):
            structure = unit_rows(views.links)
            confidence = link_confidence(views.degrees, settings["trust"])
            if confidence is not None:
                structure = structure * confidence[:, None]
            imputed = structure.copy()
            ridge = Ridge(alpha=settings["ridge_alpha"]).fit(content[known], structure[known])
            imputed[new] = unit_rows(ridge.predict(content[new]))
            embedding = np.hstack((content, settings["link_weight"] * imputed))
        elif base == "graphcca":
            embedding = joint_space(settings["latent_dim"])
        elif base.startswith("graphcca shared"):
            embedding = shared_space(
                views, linked, settings["latent_dim"], settings["weight"], settings["trust"]
            )
            if base.endswith("+ text"):
                embedding = np.hstack((unit_rows(embedding), settings["text_weight"] * content))
        else:
            latent = unit_rows(joint_space(settings["latent_dim"]))
            embedding = np.hstack((latent, settings["text_weight"] * content))
        yield method, settings, cosine_scorer(embedding)


def validate(config, adjacency, features, seed):
    """Validation AUC on nodes held out from those the test split leaves known."""
    test_split = _test_split(config, adjacency, seed)
    fraction = config.test_fraction
    split = split_nodes(adjacency, fraction, np.random.default_rng(seed + 1), test_split.new)
    choices = [(method, s) for method, all_s in grid(config).items() for s in all_s]
    negatives = {"uniform": split.uniform, "two_hop": split.two_hop}
    # The excluded test nodes are left out of the text statistics and CCA too.
    return [
        {
            "method": method,
            "settings": settings,
            "val": {k: evaluate(split.positives, negatives[k], score)["auc"] for k in NEGATIVES},
        }
        for method, settings, score in _scores(config, split, features, seed, choices)
    ]


def test(config, adjacency, features, seed, chosen):
    """Return ``{method: {negatives: metrics}}``; ``chosen[method][negatives]`` are settings."""
    split = _test_split(config, adjacency, seed)
    negatives = {"uniform": split.uniform, "two_hop": split.two_hop}
    choices = [(m, by_kind[k]) for m, by_kind in chosen.items() for k in NEGATIVES]
    kinds = [k for _ in chosen for k in NEGATIVES]
    results = {}
    scored = _scores(config, split, features, seed, choices)
    for kind, (method, _, score) in zip(kinds, scored, strict=True):
        row = results.setdefault(method, {})
        row[kind] = evaluate(split.positives, negatives[kind], score)
    return results
