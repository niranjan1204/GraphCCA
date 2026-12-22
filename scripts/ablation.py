"""What the way of fitting Bayesian CCA contributes, on the test splits.

python scripts/ablation.py --jobs 4

Same model, priors and views in every row; only the start of the fit and the mean term change.
The lower bound can be compared between rows that treat the mean the same way.
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from graphcca.cli import FIRST_TEST_SEED
from graphcca.config import Config
from graphcca.data import load_labels, load_planetoid
from graphcca.embeddings import build_views, fit_cca
from graphcca.link_prediction import cosine_scorer, evaluate
from graphcca.node_task import accuracy
from graphcca.splits import split_edges

FITS = {
    "random start": {"start": "random", "warmup": 0, "centre": False},
    "random start, mean term": {"start": "random", "warmup": 0, "centre": True},
    "warmed start": {"centre": False},
    "warmed start, mean term (used)": {},
}


def trial(dataset, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = Config.load(f"configs/{dataset}.json")
    tuned = json.loads(Path(f"configs/tuned/{dataset}.json").read_text())
    config = config.with_values(tuned["views"])
    latent_dim = tuned["links"]["graphcca"]["unsupervised"]["uniform"]["settings"]["latent_dim"]
    adjacency, features = load_planetoid(dataset, config.data_dir)
    split = split_edges(
        adjacency, config.test_fraction, config.val_fraction, np.random.default_rng(seed)
    )
    views = build_views(config, split.train_adjacency, features, seed)
    every_edge = build_views(config, adjacency, features, seed)
    labels = load_labels(dataset, config.data_dir)

    rows = {}
    for name, options in FITS.items():
        model = fit_cca(config, views.text, views.links, latent_dim, **options)
        score = cosine_scorer(model.latent)
        other = fit_cca(config, every_edge.text, every_edge.links, latent_dim, **options)
        rows[name] = {
            "AUC, random": evaluate(split.test_pos, split.test_neg, score)["auc"],
            "AUC, two-hop": evaluate(split.test_pos, split.test_hard, score)["auc"],
            "Node accuracy": accuracy(other.latent, labels)[1],
            "Dimensions used": int((model.loading_strength() > 1e-3).any(axis=0).sum()),
            "Lower bound": model.bounds[-1],
        }
    return rows


def _format(column, value):
    if column in ("Dimensions used", "Lower bound"):
        return f"{value:,.0f}"
    return f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    lines = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for dataset in ("cora", "citeseer", "pubmed"):
            seeds = range(FIRST_TEST_SEED, FIRST_TEST_SEED + args.seeds)
            runs = list(pool.map(trial, [dataset] * args.seeds, seeds))
            columns = list(runs[0][next(iter(FITS))])
            lines += [f"### {dataset}", "", "| Fit | " + " | ".join(columns) + " |"]
            lines.append("|---" * (len(columns) + 1) + "|")
            for name in FITS:
                cells = [statistics.mean(r[name][c] for r in runs) for c in columns]
                text = [_format(c, v) for c, v in zip(columns, cells, strict=True)]
                lines.append(f"| {name} | " + " | ".join(text) + " |")
            lines.append("")
            print("\n".join(lines), flush=True)
            Path("results/ablation.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
