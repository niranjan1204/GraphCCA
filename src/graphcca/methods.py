"""Every embedding that is compared, and the settings each one can be tuned over.

``grid`` lists the settings tried for each method and ``Embedder`` turns a method and one of its
settings into node vectors. All methods share the two views, so none gets better inputs.
"""

from itertools import product

import numpy as np
import torch

from graphcca.cca import classical_cca
from graphcca.embeddings import (
    beside_views,
    fit_cca,
    fit_shared,
    link_block,
    link_confidence,
    shared_dims,
    unit_rows,
)
from graphcca.gae import graph_autoencoder

# Trained link predictors are not fitted on these: they are as wide as the vocabulary.
UNTRAINED = ("words", "tf-idf words")
# What GraphCCA is built from, plain or trained on links as well.
BUILDING_BLOCKS = ("words", "tf-idf words", "text autoencoder", "deepwalk", "concat")
LINKED_BLOCKS = ("linked autoencoder", "linked deepwalk", "linked concat")
# "linked <method>" is the method on the link-trained views; "linked autoencoder" is the
# text autoencoder's linked version.
LINKED = {
    "linked autoencoder": "text autoencoder",
    "linked deepwalk": "deepwalk",
    "linked concat": "concat",
    "linked graphcca shared": "graphcca shared",
    "linked graphcca shared + views": "graphcca shared + views",
}
# One setting each, fixed in advance, to show what tuning adds.
DEFAULT_WEIGHTS = {"text_weight": 1.0, "link_weight": 1.0}


def defaults(widest):
    shared = {"latent_dim": widest, "weight": "agreement", "trust": 1.0}
    return {
        "default concat": [{"link_weight": 1.0, "trust": 1.0}],
        "default graphcca shared + views": [shared | DEFAULT_WEIGHTS],
    }


def grid(config):
    """Return ``{method: [settings, ...]}``."""
    search = config.search
    widest = min(config.text_dim, config.node_dim)
    classical = [{"latent_dim": k} for k in shared_dims(config, widest)]
    trust = [{"trust": t} for t in search["link_trust"]]
    shared = [k | {"weight": w} | t for k, w, t in product(classical, search["cca_weight"], trust)]
    latent = [{"latent_dim": k} for k in search["latent_dim"]]
    weights = [
        {"text_weight": t, "link_weight": w}
        for t, w in product(search["text_weight"], search["link_weight"])
    ]
    concat = [{"link_weight": w} | t for w, t in product(search["concat_weight"], trust)]
    shared_views = [
        classical[-1] | {"weight": w} | weight | t
        for w, weight, t in product(search["cca_weight"], weights, trust)
    ]
    gae = [{"hidden": h, "dim": d} for h, d in search["gae_size"]]
    return {
        "words": [{}],
        "tf-idf words": [{}],
        "text autoencoder": [{}],
        "deepwalk": [{}],
        "concat": concat,
        "classical cca": classical,
        "gae (links)": gae,
        "vgae (links + words)": gae,
        "graphcca shared": shared,
        "graphcca shared + views": shared_views,
        "graphcca": latent,
        "graphcca + views": [k | w for k, w in product(latent[1:] or latent, weights)],
        "classical cca + views": [k | w for k, w in product(classical[-1:], weights)],
        "linked autoencoder": [{}],
        "linked deepwalk": [{}],
        "linked concat": concat,
        "linked graphcca shared": shared,
        "linked graphcca shared + views": shared_views,
    } | defaults(classical[-1]["latent_dim"])


class Embedder:
    """Builds the embeddings of one set of views, fitting each CCA and autoencoder once.

    ``split`` supplies the training and validation edges of the graph autoencoders.
    """

    def __init__(self, config, views, split, seed):
        self.config, self.views, self.split, self.seed = config, views, split, seed
        self._cache = {}

    def __call__(self, method, settings):
        method = method.removeprefix("default ")
        linked = method in LINKED
        method = LINKED.get(method, method)
        views = self.views.linked() if linked else self.views
        if method == "words":
            return views.words
        if method == "tf-idf words":
            return views.tfidf
        if method == "text autoencoder":
            return views.text
        if method == "deepwalk":
            return views.links
        confidence = link_confidence(views.degrees, settings.get("trust", 0))
        if method == "concat":
            return np.hstack(
                (unit_rows(views.text), link_block(views, settings["link_weight"], confidence))
            )
        if method.startswith("classical cca"):
            latent = self._once(
                ("classical", settings["latent_dim"]),
                lambda: classical_cca(views.text, views.links, settings["latent_dim"]),
            )
        elif method.startswith("graphcca shared"):
            model = self.shared(settings["latent_dim"], settings.get("trust", 0), linked)
            latent = model.embed(views.text, views.links, settings["weight"], confidence)
        elif method.startswith("graphcca"):
            latent = self.cca(settings["latent_dim"]).latent
        else:
            return self._once((method, *settings.values()), lambda: self._gae(method, settings))
        if method.endswith("+ views"):
            return beside_views(
                latent, views, settings["text_weight"], settings["link_weight"], confidence
            )
        return latent

    def cca(self, latent_dim):
        return self._once(
            ("bayesian", latent_dim),
            lambda: fit_cca(self.config, self.views.text, self.views.links, latent_dim),
        )

    def shared(self, latent_dim, trust=0, linked=False):
        views = self.views.linked() if linked else self.views
        return self._once(
            ("shared", latent_dim, trust, linked),
            lambda: fit_shared(
                self.config,
                views.text,
                views.links,
                latent_dim,
                link_confidence(views.degrees, trust),
            ),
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
