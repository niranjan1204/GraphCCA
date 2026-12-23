import numpy as np
import pytest
import scipy.sparse as sp
import torch

from graphcca.autoencoder import compress_features, tfidf
from graphcca.cca import classical_cca, fit_bayesian_cca, fit_shared_cca
from graphcca.deepwalk import deepwalk, random_walks
from graphcca.gae import graph_autoencoder
from graphcca.link_prediction import (
    NEGATIVES,
    adamic_adar_scorer,
    dot_scorer,
    evaluate,
    fit_scorer,
)
from graphcca.new_node_task import split_nodes
from graphcca.splits import split_edges


def two_communities(size=30, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], size)
    probability = np.where(labels[:, None] == labels[None, :], 0.4, 0.01)
    upper = np.triu(rng.random(probability.shape) < probability, k=1)
    return sp.csr_matrix((upper | upper.T).astype(float))


def two_views(samples=500, seed=0):
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal((samples, 2))
    first = shared @ rng.standard_normal((2, 10)) + 0.1 * rng.standard_normal((samples, 10))
    second = shared @ rng.standard_normal((2, 8)) + 0.1 * rng.standard_normal((samples, 8))
    return shared, first, second


def fit_quality(latent, target):
    coefficients = np.linalg.lstsq(latent, target, rcond=None)[0]
    return np.corrcoef((latent @ coefficients).ravel(), target.ravel())[0, 1]


def test_walks_follow_edges_and_stop_at_isolated_nodes():
    adjacency = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]]))
    walks = random_walks(adjacency, 2, 5, np.random.default_rng(0))
    assert len(walks) == 6
    assert [2] in walks
    assert all(adjacency[a, b] for walk in walks for a, b in zip(walk, walk[1:], strict=False))


def test_deepwalk_places_a_community_closer_than_the_other():
    embedding = deepwalk(two_communities(), 8, 10, 20, 5, np.random.default_rng(0), seed=0)
    unit = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
    similarity = unit @ unit.T
    assert similarity[:30, :30].mean() > similarity[:30, 30:].mean()


def test_autoencoder_encodes_every_node_even_when_fitted_on_some():
    torch.manual_seed(0)
    features = np.random.default_rng(0).random((20, 16))
    for hidden in (0, 8):
        codes = compress_features(features, 4, 2, 8, hidden=hidden, fit_on=np.arange(10))
        assert codes.shape == (20, 4)


def test_tfidf_gives_unit_rows_and_favours_rare_words():
    counts = np.array([[1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=float)
    weighted = tfidf(counts)
    np.testing.assert_allclose(np.linalg.norm(weighted[:3], axis=1), 1, rtol=1e-6)
    assert weighted[0, 1] > weighted[0, 0]
    assert not weighted[3].any()


def test_cca_bound_never_decreases_and_recovers_the_shared_signal():
    shared, first, second = two_views()
    model = fit_bayesian_cca(first, second, latent_dim=4)

    steps = np.diff(model.bounds)
    assert (steps >= -1e-9 * np.abs(model.bounds[1:])).all()
    assert fit_quality(model.latent, shared) > 0.98


def test_cca_infers_the_latent_of_new_samples_from_one_view():
    shared, first, second = two_views()
    model = fit_bayesian_cca(first[:400], second[:400], latent_dim=4)
    coefficients = np.linalg.lstsq(model.latent, shared[:400], rcond=None)[0]
    predicted = model.infer(0, first[400:]) @ coefficients
    assert np.corrcoef(predicted.ravel(), shared[400:].ravel())[0, 1] > 0.95


def test_cca_has_a_mean_term():
    shared, first, second = two_views()
    model = fit_bayesian_cca(first + 50, second - 20, latent_dim=4)
    assert fit_quality(model.latent, shared) > 0.98
    np.testing.assert_allclose(model.infer(0, first + 50), model.latent, atol=0.2)


def test_cca_warm_up_reaches_at_least_the_bound_of_the_plain_fit():
    _, first, second = two_views()
    plain = fit_bayesian_cca(first, second, latent_dim=8, start="random", warmup=0)
    warmed = fit_bayesian_cca(first, second, latent_dim=8)
    assert warmed.bounds[-1] >= plain.bounds[-1] - 1e-4 * abs(plain.bounds[-1])


def views_with_private_structure(samples=800, seed=1):
    """Two shared factors, and in each view two stronger factors the other never sees."""
    rng = np.random.default_rng(seed)
    shared, own_first, own_second = (rng.standard_normal((samples, 2)) for _ in range(3))
    views = []
    for own, width in ((own_first, 10), (own_second, 8)):
        noise = 0.1 * rng.standard_normal((samples, width))
        views.append(
            shared @ rng.standard_normal((2, width))
            + 3 * own @ rng.standard_normal((2, width))
            + noise
        )
    return shared, np.hstack((own_first, own_second)), *views


def test_shared_cca_bound_never_decreases_and_leaves_private_structure_out():
    shared, private, first, second = views_with_private_structure()
    model = fit_shared_cca(first, second, latent_dim=2)

    steps = np.diff(model.bounds)
    assert model.converged
    assert (steps >= -1e-9 * np.abs(model.bounds[1:])).all()
    assert (model.correlations > 0.9).all()
    embedding = model.embed(first, second, weight="flat")
    assert fit_quality(embedding, shared) > 0.98
    assert fit_quality(embedding, private) < 0.2


def test_shared_cca_weights_directions_by_their_correlation():
    _, first, second = two_views()
    model = fit_shared_cca(first, second, latent_dim=4)
    r = model.correlations
    assert (np.diff(r) <= 0).all()
    np.testing.assert_allclose(
        model.embed(first, second),
        model.embed(first, second, weight="flat") * np.sqrt(r / (1 - r**2)),
    )
    with pytest.raises(ValueError, match="weight"):
        model.embed(first, second, weight="other")


def test_shared_cca_places_a_new_sample_from_one_view():
    shared, _, first, second = views_with_private_structure()
    model = fit_shared_cca(first[:600], second[:600], latent_dim=2)
    coefficients = np.linalg.lstsq(model.embed(first[:600], second[:600]), shared[:600], rcond=None)
    predicted = model.embed(first[600:]) @ coefficients[0]
    assert np.corrcoef(predicted.ravel(), shared[600:].ravel())[0, 1] > 0.95


def test_shared_cca_confidence_sets_how_far_the_second_view_counts():
    _, first, second = two_views()
    plain = fit_shared_cca(first, second, latent_dim=2)
    full = fit_shared_cca(first, second, latent_dim=2, confidence=np.ones(len(first)))
    np.testing.assert_allclose(full.embed(first, second), plain.embed(first, second), atol=1e-6)

    confidence = np.where(np.arange(len(first)) % 2, 1.0, 0.0)
    model = fit_shared_cca(first, second, latent_dim=2, confidence=confidence)
    assert model.converged
    # A node with no confidence is placed by its first view alone.
    np.testing.assert_allclose(
        model.embed(first, second, confidence=confidence)[confidence == 0],
        model.embed(first)[confidence == 0],
    )
    with pytest.raises(ValueError, match="confidence"):
        fit_shared_cca(first, second, latent_dim=2, confidence=2 * confidence)


def test_shared_cca_rejects_more_dimensions_than_a_view_has():
    _, first, second = two_views()
    with pytest.raises(ValueError, match="narrower"):
        fit_shared_cca(first, second, latent_dim=9)


def test_classical_cca_recovers_the_shared_signal():
    shared, first, second = two_views()
    assert fit_quality(classical_cca(first, second, 2), shared) > 0.98


def test_every_scorer_and_the_heuristic_beat_chance_on_communities():
    torch.manual_seed(0)
    adjacency = two_communities()
    split = split_edges(adjacency, 0.1, 0.1, np.random.default_rng(0))
    rng = np.random.default_rng(0)
    membership = np.repeat(np.eye(2), 30, axis=0) + 0.05 * rng.random((60, 2))
    scorers = [{"kind": "cosine"}]
    scorers += [{"kind": k, "rate": 0.05, "hard_fraction": 0.5} for k in ("metric", "tanh")]
    for scorer in scorers:
        fitted = fit_scorer(scorer, membership, split, 100, 100, seed=0)
        assert set(fitted) == set(NEGATIVES)
        assert evaluate(split.test_pos, split.test_neg, fitted["uniform"][1])["auc"] > 0.7
    for score in (
        adamic_adar_scorer(split.train_adjacency),
        dot_scorer(graph_autoencoder(split, epochs=50)),
    ):
        assert evaluate(split.test_pos, split.test_neg, score)["auc"] > 0.7


def test_new_nodes_keep_no_edge_in_the_known_graph():
    split = split_nodes(two_communities(), 0.1, np.random.default_rng(0))
    assert split.known_adjacency[split.new].nnz == 0
    assert set(split.positives[:, 0]) <= set(split.new)
    assert set(split.positives[:, 1]) <= set(split.known)
    assert set(split.uniform[:, 1]) <= set(split.known)
