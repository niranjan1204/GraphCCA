"""The two views of a node and the ways of combining them."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from graphcca.autoencoder import compress_features, tfidf
from graphcca.cca import fit_bayesian_cca, fit_shared_cca
from graphcca.deepwalk import deepwalk, linked_deepwalk
from graphcca.splits import link_pairs


@dataclass(frozen=True)
class Views:
    words: np.ndarray  # raw bag of words, (num_nodes, vocabulary)
    tfidf: np.ndarray
    text: np.ndarray  # autoencoder compression of the tf-idf vectors
    links: np.ndarray  # DeepWalk
    degrees: np.ndarray = None  # links per node in the graph the views were learned from
    linked_text: np.ndarray = None  # the autoencoder trained on links as well
    linked_links: np.ndarray = None  # DeepWalk trained on links as well

    def linked(self):
        """The same nodes with the two link-trained views in place of the plain ones."""
        return replace(self, text=self.linked_text, links=self.linked_links)


def text_view(config, weighted, seed, fit_on=None, links=None):
    torch.manual_seed(seed)
    return compress_features(
        weighted,
        config.text_dim,
        config.autoencoder_epochs,
        config.autoencoder_batch_size,
        noise=config.text_noise,
        hidden=config.text_hidden,
        fit_on=fit_on,
        links=links,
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


def linked_text_view(config, weighted, adjacency, hard_pairs, seed, fit_on=None):
    edges, hard = link_pairs(adjacency, hard_pairs)
    links = (edges, hard, config.text_link_loss, config.text_link_hard)
    return text_view(config, weighted, seed, fit_on, links)


def linked_link_view(config, adjacency, hard_pairs, seed):
    edges, hard = link_pairs(adjacency, hard_pairs)
    return linked_deepwalk(
        adjacency,
        config.node_dim,
        config.walks_per_node,
        config.walk_length,
        np.random.default_rng(seed),
        seed,
        (edges, hard, config.walk_link_loss, config.walk_link_hard),
        window=config.word2vec_window,
        steps=config.walk_steps,
        batch=config.walk_batch,
    )


def build_views(config, adjacency, features, seed, fit_on=None, hard_pairs=None):
    """Every view of every node, learned from ``adjacency`` and the words.

    ``hard_pairs`` are the two-hop pairs the linked views may use as negatives; by default all
    those of ``adjacency``.
    """
    words = features.toarray()
    weighted = tfidf(words, fit_on)
    return Views(
        words,
        weighted,
        text_view(config, weighted, seed, fit_on),
        link_view(config, adjacency, seed),
        np.asarray(adjacency.sum(axis=1)).ravel(),
        linked_text_view(config, weighted, adjacency, hard_pairs, seed, fit_on),
        linked_link_view(config, adjacency, hard_pairs, seed),
    )


def link_confidence(degrees, trust):
    """How far each node's DeepWalk vector is trusted: ``links / (links + trust)``.

    ``trust`` is the number of links at which a vector counts half. Zero switches trust off and
    returns ``None``.
    """
    return degrees / (degrees + trust) if trust else None


def fit_cca(config, first, second, latent_dim, **options):
    options = {"warmup": config.cca_warmup} | options
    return fit_bayesian_cca(
        first, second, latent_dim, config.cca_tolerance, config.cca_max_iterations, **options
    )


def fit_shared(config, first, second, latent_dim, confidence=None):
    return fit_shared_cca(
        first,
        second,
        latent_dim,
        config.cca_tolerance,
        config.cca_max_iterations,
        confidence=confidence,
    )


def shared_dims(config, narrower):
    """The latent sizes to try when only shared dimensions exist."""
    return sorted({min(k, narrower) for k in config.search["latent_dim"]})


def unit_rows(view):
    norms = np.linalg.norm(view, axis=1, keepdims=True)
    return view / np.where(norms == 0, 1, norms)


def link_block(views, weight, confidence=None):
    """Unit DeepWalk vectors times ``weight``, shrunk towards zero where trust is low."""
    block = weight * unit_rows(views.links)
    return block if confidence is None else block * confidence[:, None]


def beside_views(latent, views, text_weight, link_weight, confidence=None):
    """A latent embedding with each node's own two views next to it.

    The CCA latent is a low-rank summary of the views; this keeps what only one view knows.
    Every block has unit length per node before weighting; the DeepWalk block is then scaled
    by the node's ``confidence``.
    """
    blocks = [unit_rows(latent), text_weight * unit_rows(views.text)]
    if link_weight:
        blocks.append(link_block(views, link_weight, confidence))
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
