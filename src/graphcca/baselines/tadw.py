"""TADW (Yang et al., 2015): DeepWalk as matrix factorisation with text features."""

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD


def tadw(
    adjacency,
    features,
    seed,
    dim=80,
    penalty=0.2,
    text_dim=200,
    iterations=20,
    fit_on=None,
    apply=None,
):
    """Factorise ``M ~ W' H T'`` by alternating least squares.

    ``M = (P + P^2) / 2`` for the row-normalised adjacency ``P`` and ``T`` is the SVD of the
    text features. Returns ``(structure, text)``: ``W'`` and ``T H'``, each ``(num_nodes, dim)``.
    A node with no edge has a zero row in ``W'``, so ``text`` alone places a new node; ``apply``
    gives the features of the nodes to return ``text`` for, if not those factorised.
    """
    rng = np.random.default_rng(seed)
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    walk = sp.diags(1 / np.where(degrees == 0, 1, degrees)) @ adjacency
    proximity = ((walk + walk @ walk) / 2).tocsr()

    text_dim = min(text_dim, min(features.shape) - 1)
    svd = TruncatedSVD(text_dim, random_state=seed)
    svd.fit(features if fit_on is None else features[fit_on])
    text = svd.transform(features)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)

    # Both updates are exact ridge solutions; the second is a Sylvester equation.
    gram_values, gram_vectors = np.linalg.eigh(text.T @ text)
    mapping = rng.standard_normal((dim, text_dim)) / np.sqrt(text_dim)  # H
    for _ in range(iterations):
        basis = mapping @ text.T
        nodes = np.linalg.solve(basis @ basis.T + penalty * np.eye(dim), (proximity @ basis.T).T)
        values, vectors = np.linalg.eigh(nodes @ nodes.T)
        target = (proximity.T @ nodes.T).T @ text
        rotated = vectors.T @ target @ gram_vectors
        rotated /= np.outer(values, gram_values) + penalty
        mapping = vectors @ rotated @ gram_vectors.T
    if apply is not None:
        text = svd.transform(apply)
        text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    return nodes.T, text @ mapping.T
