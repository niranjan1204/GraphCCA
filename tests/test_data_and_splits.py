import pickle

import numpy as np
import pytest

from graphcca.data import _DataOnlyUnpickler, load_labels, load_planetoid
from graphcca.new_node_task import split_nodes
from graphcca.splits import split_edges

SHAPES = {"cora": (2708, 1433, 7), "citeseer": (3327, 3703, 6), "pubmed": (19717, 500, 3)}


@pytest.fixture(scope="module", params=sorted(SHAPES))
def dataset(request):
    return request.param, *load_planetoid(request.param, "data/planetoid")


def test_shapes_match_the_published_datasets(dataset):
    name, adjacency, features = dataset
    nodes, width, classes = SHAPES[name]
    labels = load_labels(name, "data/planetoid")
    assert adjacency.shape == (nodes, nodes)
    assert features.shape == (nodes, width)
    assert len(np.unique(labels.classes)) == classes
    assert len(labels.train) == 20 * classes and len(labels.test) == 1000
    assert not set(labels.train) & set(labels.test)


def test_adjacency_is_symmetric_without_self_loops(dataset):
    _, adjacency, _ = dataset
    assert (adjacency != adjacency.T).nnz == 0
    assert not adjacency.diagonal().any()


def test_split_holds_out_edges_and_never_reuses_a_pair(dataset):
    _, adjacency, _ = dataset
    split = split_edges(adjacency, 0.1, 0.05, np.random.default_rng(0))

    def pairs(*groups):
        return [tuple(sorted(pair)) for group in groups for pair in group.tolist()]

    positives = pairs(split.train_pos, split.val_pos, split.test_pos)
    uniform = pairs(split.train_neg, split.val_neg, split.test_neg)
    hard = pairs(split.val_hard, split.test_hard)

    assert len(set(positives)) == len(positives) == adjacency.nnz // 2
    for negatives in (uniform, hard):
        assert len(set(negatives)) == len(negatives)
        assert not set(negatives) & set(positives)
    held_out = np.vstack((split.val_pos, split.test_pos))
    assert not np.asarray(split.train_adjacency[held_out[:, 0], held_out[:, 1]]).any()


def test_keep_every_node_leaves_each_node_a_training_edge(dataset):
    adjacency = dataset[1]
    split = split_edges(adjacency, 0.1, 0.05, np.random.default_rng(0), keep_every_node=True)
    linked = np.asarray(adjacency.sum(axis=1)).ravel() > 0
    assert np.all(np.asarray(split.train_adjacency.sum(axis=1)).ravel()[linked] > 0)
    plain = split_edges(adjacency, 0.1, 0.05, np.random.default_rng(0))
    assert len(split.test_pos) == len(plain.test_pos)


def test_hard_negatives_share_a_neighbour(dataset):
    _, adjacency, _ = dataset
    split = split_edges(adjacency, 0.1, 0.05, np.random.default_rng(0))
    for a, b in split.test_hard[:50]:
        assert adjacency[[a]].multiply(adjacency[[b]]).nnz > 0


def test_training_two_hop_pool_uses_the_training_graph_only(dataset):
    _, adjacency, _ = dataset
    split = split_edges(adjacency, 0.1, 0.05, np.random.default_rng(0))
    sample = split.train_hard[:: max(len(split.train_hard) // 200, 1)]
    train = split.train_adjacency
    for a, b in sample:
        assert not train[a, b] and train[[a]].multiply(train[[b]]).nnz > 0
    pool = {tuple(p) for p in split.train_hard.tolist()}
    negatives = np.sort(np.vstack((split.test_neg, split.test_hard, split.val_hard)), axis=1)
    assert not pool & {tuple(p) for p in negatives.tolist()}


def test_new_node_validation_never_touches_the_test_nodes():
    adjacency, _ = load_planetoid("cora", "data/planetoid")
    test = split_nodes(adjacency, 0.1, np.random.default_rng(0))
    val = split_nodes(adjacency, 0.1, np.random.default_rng(1), excluded=test.new)
    assert not set(test.new) & (set(val.new) | set(val.known))
    assert val.known_adjacency[test.new].nnz == 0
    for pairs in (val.positives, val.uniform, val.two_hop):
        assert not set(pairs.ravel()) & set(test.new)


def test_loader_refuses_pickles_that_would_run_code(tmp_path):
    path = tmp_path / "evil"
    path.write_bytes(pickle.dumps(print))
    with open(path, "rb") as handle, pytest.raises(pickle.UnpicklingError, match="Refusing"):
        _DataOnlyUnpickler(handle).load()
