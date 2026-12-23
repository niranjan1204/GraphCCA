"""Experiment configuration, loaded from a JSON file."""

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path


def default_search():
    """The values tried on the validation data. Every method is tuned from these."""
    return {
        "text_dim": [64, 128],
        "text_noise": [0.3, 0.5, 0.7],
        "node_dim": [50, 128],
        "skip_gram": [False, True],
        "word2vec_epochs": [5],
        "latent_dim": [16, 32, 64],
        "cca_weight": ["agreement", "flat"],
        # Combining methods get the same number of settings: 24 each.
        "link_trust": [0.0, 1.0, 10.0],
        "text_weight": [1.0, 4.0],
        "link_weight": [0.0, 0.5],
        "concat_weight": [0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0],
        "new_concat_weight": [0.25, 0.5, 1.0, 2.0],
        "new_text_weight": [0.0, 0.5, 1.0, 2.0, 4.0],
        "ridge_alpha": [1.0, 10.0],
        # The linked baselines: weight of the citation loss, share of two-hop negatives.
        "text_link_loss": [0.0, 0.3, 1.0, 3.0],
        "text_link_hard": [0.0, 0.5],
        "walk_link_loss": [0.0, 0.3, 1.0, 3.0],
        "walk_link_hard": [0.0, 0.5],
        "gae_size": [[32, 16], [64, 32], [128, 64]],
        "metric_rate": [0.003],
        "hard_fraction": [0.0, 0.5, 1.0],
    }


@dataclass(frozen=True)
class Config:
    dataset: str
    data_dir: str = "data/planetoid"
    test_fraction: float = 0.1
    val_fraction: float = 0.05
    # DeepWalk
    walks_per_node: int = 25
    walk_length: int = 100
    word2vec_epochs: int = 5
    word2vec_window: int = 10
    node_dim: int = 50
    skip_gram: bool = False
    # Text autoencoder
    text_dim: int = 64
    text_noise: float = 0.5
    text_hidden: int = 0
    autoencoder_epochs: int = 30
    autoencoder_batch_size: int = 256
    # Linked views: trained on their own loss plus a citation-link loss
    text_link_loss: float = 1.0
    text_link_hard: float = 0.0
    walk_link_loss: float = 1.0
    walk_link_hard: float = 0.0
    walk_steps: int = 3000
    walk_batch: int = 8192
    # Bayesian CCA
    cca_tolerance: float = 1e-6
    cca_max_iterations: int = 2000
    cca_warmup: int = 100
    # Link predictor
    predictor_epochs: int = 150
    predictor_batch: int = 5000
    # Validation search
    tune_seeds: int = 3
    search: dict = field(default_factory=default_search)

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text())
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        if "search" in values:
            stray = set(values["search"]) - set(default_search())
            if stray:
                raise ValueError(f"Unknown search keys in {path}: {sorted(stray)}")
            values["search"] = default_search() | values["search"]
        return cls(**values)

    def with_values(self, values):
        return replace(self, **values)

    def as_dict(self):
        return asdict(self)
