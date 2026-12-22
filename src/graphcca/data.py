"""Loading of the Planetoid citation networks (Cora, Citeseer, Pubmed)."""

import pickle
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp

# Everything the Planetoid pickles refer to. Anything else is refused.
ALLOWED_GLOBALS = {
    ("__builtin__", "list"),
    ("collections", "defaultdict"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("scipy.sparse.csr", "csr_matrix"),
}


class _DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"Refusing to load {module}.{name}")
        return super().find_class(module, name)


@dataclass(frozen=True)
class NodeLabels:
    """Class of each node and the standard Planetoid node classification split."""

    classes: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def load_planetoid(name, data_dir):
    """Return ``(adjacency, features)`` as CSR matrices with matching node order."""
    data_dir = Path(data_dir)
    parts = {part: _load(data_dir, name, part) for part in ("x", "tx", "allx", "graph")}
    features = _stack(data_dir, name, parts["allx"], parts["tx"]).tocsr().astype(np.float32)
    adjacency = sp.csr_matrix(nx.adjacency_matrix(nx.from_dict_of_lists(parts["graph"])))
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency, features


def load_labels(name, data_dir):
    data_dir = Path(data_dir)
    y, ally, ty = (_load(data_dir, name, part) for part in ("y", "ally", "ty"))
    one_hot = _stack(data_dir, name, sp.csr_matrix(ally), sp.csr_matrix(ty)).toarray()
    train = np.arange(len(y))
    return NodeLabels(
        classes=one_hot.argmax(axis=1),
        train=train,
        val=np.arange(len(y), len(y) + 500),
        test=np.sort(_test_order(data_dir, name)),
    )


def _load(data_dir, name, part):
    with open(data_dir / f"ind.{name}.{part}", "rb") as handle:
        # The files are Python 2 pickles, hence latin1.
        return _DataOnlyUnpickler(handle, encoding="latin1").load()


def _test_order(data_dir, name):
    return [int(line) for line in (data_dir / f"ind.{name}.test.index").read_text().split()]


def _stack(data_dir, name, known, test):
    """Join the two row blocks and put the test rows in node order."""
    order = _test_order(data_dir, name)
    ordered = np.sort(order)

    # Citeseer has isolated nodes that are missing from the test block; give them zero rows.
    full_range = ordered[-1] - ordered[0] + 1
    if full_range != test.shape[0]:
        padded = sp.lil_matrix((full_range, test.shape[1]))
        padded[ordered - ordered[0], :] = test
        test = padded

    rows = sp.vstack((known, test)).tolil()
    rows[order, :] = rows[ordered, :]
    return rows
