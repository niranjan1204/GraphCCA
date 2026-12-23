"""Train, validation and test edge splits for link prediction."""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class EdgeSplit:
    """Each edge array has shape ``(n, 2)`` and lists every undirected pair once.

    ``*_neg`` are unlinked pairs drawn uniformly. ``*_hard`` are unlinked pairs that share a
    neighbour, which are much harder to tell apart from real links. ``train_hard`` is a pool of
    every such pair found in the training graph alone, so it uses no held-out edge.
    """

    train_pos: np.ndarray
    train_neg: np.ndarray
    val_pos: np.ndarray
    val_neg: np.ndarray
    test_pos: np.ndarray
    test_neg: np.ndarray
    train_hard: np.ndarray
    val_hard: np.ndarray
    test_hard: np.ndarray
    train_adjacency: sp.csr_matrix

    def with_hard_negatives(self):
        """The same split with two-hop pairs as the validation and test negatives."""
        return replace(self, val_neg=self.val_hard, test_neg=self.test_hard)


def split_edges(adjacency, test_fraction, val_fraction, rng, keep_every_node=False):
    """Hold out test and validation edges and sample as many non-edges of each kind.

    ``train_adjacency`` contains the training edges only, so nothing learned from it can see
    a held-out edge. No validation or test negative is used twice within one kind.
    ``keep_every_node`` leaves each node at least one training edge, as Graph2Gauss does.
    """
    upper = sp.triu(adjacency, k=1).tocoo()
    edges = np.column_stack((upper.row, upper.col))
    edges = edges[rng.permutation(len(edges))]
    num_test = int(len(edges) * test_fraction)
    num_val = int(len(edges) * val_fraction)
    if keep_every_node:
        edges = _held_out_first(edges, num_test + num_val, rng)
    bounds = [num_test, num_test + num_val]

    test_pos, val_pos, train_pos = np.split(edges, bounds)
    test_neg, val_neg, train_neg = np.split(
        _sample_non_edges(adjacency.shape[0], edges, len(edges), rng), bounds
    )
    test_hard, val_hard = np.split(_sample_two_hop(adjacency, num_test + num_val, rng), bounds[:1])
    train_adjacency = adjacency_from_edges(train_pos, adjacency.shape[0])
    held_out = np.vstack((test_neg, val_neg, test_hard, val_hard))
    train_hard = _training_two_hop(train_adjacency, held_out)
    return EdgeSplit(
        train_pos=train_pos,
        train_neg=train_neg,
        val_pos=val_pos,
        val_neg=val_neg,
        test_pos=test_pos,
        test_neg=test_neg,
        train_hard=train_hard,
        val_hard=val_hard,
        test_hard=test_hard,
        train_adjacency=train_adjacency,
    )


def link_pairs(adjacency, hard_pairs=None):
    """The edges of a graph, each once, and its two-hop pairs unless a pool is given."""
    upper = sp.triu(adjacency, k=1).tocoo()
    if hard_pairs is None:
        hard_pairs = np.column_stack(_two_hop_pairs(adjacency))
    return np.column_stack((upper.row, upper.col)), hard_pairs


def _held_out_first(edges, count, rng):
    """Reorder so that the first ``count`` edges can go without leaving a node with none."""
    kept = np.zeros(len(edges), bool)
    covered = np.zeros(edges.max() + 1, bool)
    for index in rng.permutation(len(edges)):
        a, b = edges[index]
        if not (covered[a] and covered[b]):
            kept[index] = covered[a] = covered[b] = True
    free = np.flatnonzero(~kept)
    if len(free) < count:
        raise ValueError("Too few edges can be held out if every node keeps one")
    return np.vstack((edges[free], edges[kept]))


def adjacency_from_edges(edges, num_nodes):
    ones = np.ones(len(edges))
    half = sp.csr_matrix((ones, (edges[:, 0], edges[:, 1])), shape=(num_nodes, num_nodes))
    return (half + half.T).tocsr()


def _sample_non_edges(num_nodes, edges, count, rng):
    taken = {(int(a), int(b)) for a, b in edges}
    if count > num_nodes * (num_nodes - 1) // 2 - len(taken):
        raise ValueError("The graph is too dense to sample that many non-edges")
    sampled = []
    while len(sampled) < count:
        a, b = sorted(int(v) for v in rng.integers(num_nodes, size=2))
        if a != b and (a, b) not in taken:
            taken.add((a, b))
            sampled.append((a, b))
    return np.array(sampled)


def _two_hop_pairs(adjacency):
    """Every unlinked pair ``a < b`` with a common neighbour."""
    linked = adjacency.astype(bool)
    two_steps = (linked @ linked).astype(int)
    two_hop = sp.triu(two_steps - two_steps.multiply(linked), k=1).tocsr()
    two_hop.eliminate_zeros()
    return two_hop.nonzero()


def _training_two_hop(train_adjacency, excluded):
    rows, cols = _two_hop_pairs(train_adjacency)
    num_nodes = train_adjacency.shape[0]
    excluded = np.sort(excluded, axis=1)
    keep = ~np.isin(rows * num_nodes + cols, excluded[:, 0] * num_nodes + excluded[:, 1])
    return np.column_stack((rows[keep], cols[keep]))


def _sample_two_hop(adjacency, count, rng):
    rows, cols = _two_hop_pairs(adjacency)
    if count > len(rows):
        raise ValueError("The graph has too few two-hop pairs")
    chosen = rng.choice(len(rows), size=count, replace=False)
    return np.column_stack((rows[chosen], cols[chosen]))
