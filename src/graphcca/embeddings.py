"""The two views of a node and the ways of combining them."""

from dataclasses import dataclass

import numpy as np
import torch

from graphcca.autoencoder import compress_features, tfidf
from graphcca.cca import fit_bayesian_cca, fit_shared_cca
from graphcca.deepwalk import deepwalk


@dataclass(frozen=True)
class Views:
    words: np.ndarray  # raw bag of words, (num_nodes, vocabulary)
    tfidf: np.ndarray
    text: np.ndarray  # autoencoder compression of the tf-idf vectors
    links: np.ndarray  # DeepWalk


def text_view(config, weighted, seed, fit_on=None):
    torch.manual_seed(seed)
    return compress_features(
        weighted,
        config.text_dim,
        config.autoencoder_epochs,
        config.autoencoder_batch_size,
        noise=config.text_noise,
        hidden=config.text_hidden,
        fit_on=fit_on,
    )


def link_view(config, adjacency, seed):
    return deepwalk(
        adjacency,
        config.node_dim,
        config.walks_per_node,
        config.walk_length,
        config.word2vec_epochs,
        np.random.default_rng(seed),
        seed,
        window=config.word2vec_window,
        skip_gram=config.skip_gram,
    )


def build_views(config, adjacency, features, seed, fit_on=None):
    words = features.toarray()
    weighted = tfidf(words, fit_on)
    text = text_view(config, weighted, seed, fit_on)
    return Views(words, weighted, text, link_view(config, adjacency, seed))


def fit_cca(config, first, second, latent_dim, **options):
    options = {"warmup": config.cca_warmup} | options
    return fit_bayesian_cca(
        first, second, latent_dim, config.cca_tolerance, config.cca_max_iterations, **options
    )


def fit_shared(config, first, second, latent_dim):
    return fit_shared_cca(
        first, second, latent_dim, config.cca_tolerance, config.cca_max_iterations
    )


def shared_dims(config, narrower):
    """The latent sizes to try when only shared dimensions exist."""
    return sorted({min(k, narrower) for k in config.search["latent_dim"]})


def unit_rows(view):
    norms = np.linalg.norm(view, axis=1, keepdims=True)
    return view / np.where(norms == 0, 1, norms)


def beside_views(latent, views, text_weight, link_weight):
    """A latent embedding with each node's own two views next to it.

    The CCA latent is a low-rank summary of the views; this keeps what only one view knows.
    Every block has unit length per node before weighting.
    """
    blocks = [unit_rows(latent), text_weight * unit_rows(views.text)]
    if link_weight:
        blocks.append(link_weight * unit_rows(views.links))
    return np.hstack(blocks)


def describe_dimensions(model, threshold=1e-3):
    """Count the latent dimensions by which views load on them."""
    text, links = model.loading_strength() > threshold
    return {
        "latent_dim": int(len(text)),
        "shared": int(np.sum(text & links)),
        "text_only": int(np.sum(text & ~links)),
        "links_only": int(np.sum(~text & links)),
        "unused": int(np.sum(~text & ~links)),
        "iterations": len(model.bounds),
        "converged": bool(model.converged),
    }
