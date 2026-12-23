"""Node clustering: k-means on an embedding, scored against the paper topics."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph


def scores(truth, found):
    """Return accuracy under the best matching of clusters to classes, NMI and ARI."""
    table = np.zeros((found.max() + 1, truth.max() + 1))
    np.add.at(table, (found, truth), 1)
    rows, columns = linear_sum_assignment(table, maximize=True)
    return {
        "acc": float(table[rows, columns].sum() / len(truth)),
        "nmi": float(normalized_mutual_info_score(truth, found)),
        "ari": float(adjusted_rand_score(truth, found)),
    }


def cluster(embedding, truth, seed, method="kmeans", neighbours=20):
    """``method`` is ``"kmeans"``, or ``"spectral"`` on a nearest-neighbour graph as GALA uses."""
    number = int(truth.max()) + 1
    if method == "kmeans":
        found = KMeans(number, n_init=10, random_state=seed).fit_predict(embedding)
    else:
        near = kneighbors_graph(embedding, neighbours, metric="cosine")
        model = SpectralClustering(number, affinity="precomputed", random_state=seed)
        found = model.fit_predict((near + near.T) / 2)
    return scores(truth, found)
