"""Every embedding that is compared, and the settings each one can be tuned over.

``grid`` lists the settings tried for each method and ``Embedder`` turns a method and one of its
settings into node vectors. All methods share the two views, so none gets better inputs.
"""

from itertools import product

import numpy as np
import torch

from graphcca.cca import classical_cca
from graphcca.embeddings import beside_views, fit_cca, fit_shared, shared_dims, unit_rows
from graphcca.gae import graph_autoencoder

# Trained link predictors are not fitted on these: they are as wide as the vocabulary.
UNTRAINED = ("words", "tf-idf words")
BUILDING_BLOCKS = (
    "words",
    "tf-idf words",
    "text autoencoder",
    "deepwalk",
    "concat",
    "classical cca",
)


def grid(config):
    """Return ``{method: [settings, ...]}``."""
    search = config.search
    widest = min(config.text_dim, config.node_dim)
    classical = [{"latent_dim": k} for k in shared_dims(config, widest)]
    shared = [k | {"weight": w} for k, w in product(classical, search["cca_weight"])]
    latent = [{"latent_dim": k} for k in search["latent_dim"]]
    weights = [
        {"text_weight": t, "link_weight": w}
        for t, w in product(search["text_weight"], search["link_weight"])
    ]
    gae = [{"hidden": h, "dim": d} for h, d in search["gae_size"]]
    return {
        "words": [{}],
        "tf-idf words": [{}],
        "text autoencoder": [{}],
        "deepwalk": [{}],
        "concat": [{"link_weight": w} for w in search["concat_weight"]],
        "classical cca": classical,
        "gae (links)": gae,
        "vgae (links + words)": gae,
        "graphcca shared": shared,
        "graphcca shared + views": [
            k | w for k, w in product(shared[-len(search["cca_weight"]) :], weights)
        ],
        "graphcca": latent,
        "graphcca + views": [k | w for k, w in product(latent[1:] or latent, weights)],
        "classical cca + views": [k | w for k, w in product(classical[-1:], weights)],
    }


class Embedder:
    """Builds the embeddings of one set of views, fitting each CCA and autoencoder once.

    ``split`` supplies the training and validation edges of the graph autoencoders.
    """

    def __init__(self, config, views, split, seed):
        self.config, self.views, self.split, self.seed = config, views, split, seed
        self._cache = {}

    def __call__(self, method, settings):
        views = self.views
        if method == "words":
            return views.words
        if method == "tf-idf words":
            return views.tfidf
        if method == "text autoencoder":
            return views.text
        if method == "deepwalk":
            return views.links
        if method == "concat":
            return np.hstack(
                (unit_rows(views.text), settings["link_weight"] * unit_rows(views.links))
            )
        if method.startswith("classical cca"):
            latent = self._once(
                ("classical", settings["latent_dim"]),
                lambda: classical_cca(views.text, views.links, settings["latent_dim"]),
            )
        elif method.startswith("graphcca shared"):
            latent = self.shared(settings["latent_dim"]).embed(
                views.text, views.links, settings["weight"]
            )
        elif method.startswith("graphcca"):
            latent = self.cca(settings["latent_dim"]).latent
        else:
            return self._once((method, *settings.values()), lambda: self._gae(method, settings))
        if method.endswith("+ views"):
            return beside_views(latent, views, settings["text_weight"], settings["link_weight"])
        return latent

    def cca(self, latent_dim):
        return self._once(
            ("bayesian", latent_dim),
            lambda: fit_cca(self.config, self.views.text, self.views.links, latent_dim),
        )

    def shared(self, latent_dim):
        return self._once(
            ("shared", latent_dim),
            lambda: fit_shared(self.config, self.views.text, self.views.links, latent_dim),
        )

    def _gae(self, method, settings):
        torch.manual_seed(self.seed)
        variational = method.startswith("vgae")
        features = self.views.tfidf if variational else None
        return graph_autoencoder(
            self.split, features, variational, settings["hidden"], settings["dim"]
        )

    def _once(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]
