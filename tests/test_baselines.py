import numpy as np
import pytest
import scipy.sparse as sp
import torch

from graphcca import clustering
from graphcca.baselines.dgi import dgi
from graphcca.baselines.gala import gala
from graphcca.baselines.graph2gauss import graph2gauss, hop_sets
from graphcca.baselines.node2vec import biased_walks, node2vec
from graphcca.baselines.tadw import tadw
from graphcca.gae import _reconstruction_loss, graph_autoencoder
from graphcca.splits import adjacency_from_edges, split_edges


@pytest.fixture(scope="module")
def graph():
    """Two groups of 30 papers, densely linked inside, with words that tell the groups apart."""
    rng = np.random.default_rng(0)
    group = np.repeat([0, 1], 30)
    pairs = np.array([(a, b) for a in range(60) for b in range(a + 1, 60)])
    linked = rng.random(len(pairs)) < np.where(group[pairs[:, 0]] == group[pairs[:, 1]], 0.3, 0.01)
    words = rng.random((60, 20)) < np.where(group[:, None] == (np.arange(20) < 10), 0.05, 0.6)
    return adjacency_from_edges(pairs[linked], 60), sp.csr_matrix(words, dtype=np.float32), group


def test_walks_follow_edges_and_p_controls_returning(graph):
    adjacency = graph[0]
    returns = {}
    for p in (0.1, 10.0):
        walks = biased_walks(adjacency, 5, 20, p, 1.0, np.random.default_rng(0))
        steps = np.column_stack((walks[:, :-1].ravel(), walks[:, 1:].ravel()))
        steps = steps[steps[:, 1] >= 0]
        assert np.all(np.asarray(adjacency[steps[:, 0], steps[:, 1]]).ravel() > 0)
        returns[p] = np.mean(walks[:, 2:] == walks[:, :-2])
    assert returns[0.1] > 2 * returns[10.0]


def test_walks_from_an_unlinked_node_stay_empty():
    adjacency = adjacency_from_edges(np.array([[0, 1]]), 3)
    walks = biased_walks(adjacency, 1, 4, 1.0, 1.0, np.random.default_rng(0))
    assert np.all(walks[walks[:, 0] == 2, 1:] == -1)


def test_hop_sets_hold_nodes_at_exactly_that_distance():
    path = adjacency_from_edges(np.array([[0, 1], [1, 2], [2, 3]]), 4)
    sets = [s.toarray() for s in hop_sets(path, 3)]
    assert [np.flatnonzero(s[0]).tolist() for s in sets] == [[1], [2], [3]]


def test_cluster_scores_ignore_the_names_of_the_clusters():
    truth = np.array([0, 0, 1, 1, 2, 2])
    assert clustering.scores(truth, (truth + 1) % 3) == {"acc": 1.0, "nmi": 1.0, "ari": 1.0}


def test_written_reconstruction_gradient_matches_autograd(graph):
    split = split_edges(graph[0], 0.1, 0.05, np.random.default_rng(0))
    target = torch.as_tensor((split.train_adjacency + sp.eye(60)).toarray() > 0).float()
    codes = torch.randn(60, 4, generator=torch.Generator().manual_seed(0), requires_grad=True)
    share = target.sum()
    weight = torch.where(target > 0, 0.5 / share, 0.5 / (target.numel() - share))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        codes @ codes.T, target, weight=weight, reduction="sum"
    )
    (expected,) = torch.autograd.grad(loss, codes)
    (found,) = torch.autograd.grad(_reconstruction_loss(split)(codes), codes)
    torch.testing.assert_close(found, expected)


@pytest.mark.parametrize("method", ["node2vec", "tadw", "dgi", "gala", "graph2gauss", "arvga"])
def test_each_baseline_separates_the_two_groups(graph, method):
    adjacency, words, group = graph
    if method == "node2vec":
        codes = node2vec(adjacency, 0, dim=16)
    elif method == "tadw":
        codes = np.hstack(tadw(adjacency, words.toarray(), 0, dim=8, text_dim=10))
    elif method == "dgi":
        codes = dgi(adjacency, words, 0, dim=16)
    elif method == "gala":
        codes = gala(adjacency, words, 0, widths=(16, 8), learning_rate=1e-2, epochs=200)
    elif method == "graph2gauss":
        codes = graph2gauss(adjacency, words, 0, dim=8, hidden=32, epochs=100)[0]
    else:
        split = split_edges(adjacency, 0.0, 0.05, np.random.default_rng(0))
        codes = graph_autoencoder(split, words, True, dim=8, adversarial=True, keep="last")
    assert len(codes) == 60 and np.isfinite(codes).all()
    assert clustering.cluster(codes, group, 0)["acc"] > 0.85
