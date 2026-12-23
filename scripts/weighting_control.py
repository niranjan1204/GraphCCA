"""Is the gain of "graphcca shared" from Bayesian inference? Ordinary CCA, weighted the same way.

python scripts/weighting_control.py --jobs 4

Every row uses the settings and scorer that validation chose for "graphcca shared", on the same
test splits, with ordinary CCA in place of the Bayesian fit.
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
from graphcca.data import load_planetoid
from graphcca.embeddings import beside_views, build_views
from graphcca.link_prediction import NEGATIVES, evaluate, fit_scorer
from graphcca.splits import split_edges

SEEDS = {"cora": 10, "citeseer": 10, "pubmed": 5}
METHODS = ("graphcca shared", "graphcca shared + views")


def weighted_cca(first, second, latent_dim, weight):
    """Ordinary CCA in the coordinates and weighting of ``SharedCCA.embed``."""
    whitened = []
    for view in (first, second):
        view = np.asarray(view, dtype=np.float64)
        left = np.linalg.svd(view - view.mean(axis=0), full_matrices=False)[0]
        whitened.append(left * np.sqrt(len(view)))
    u, r, vt = np.linalg.svd(whitened[0].T @ whitened[1] / len(first))
    r = np.clip(r[:latent_dim], 0, 0.999)
    both = whitened[0] @ u[:, :latent_dim] + whitened[1] @ vt[:latent_dim].T
    both = both / np.sqrt(2 * (1 + r))
    return both * np.sqrt(r / (1 - r**2)) if weight == "agreement" else both


def trial(dataset, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = Config.load(f"configs/{dataset}.json")
    tuned = json.loads(Path(f"configs/tuned/{dataset}.json").read_text())
    config = config.with_values(tuned["views"])
    adjacency, features = load_planetoid(dataset, config.data_dir)
    split = split_edges(
        adjacency, config.test_fraction, config.val_fraction, np.random.default_rng(seed)
    )
    views = build_views(config, split.train_adjacency, features, seed)
    held_out = {"uniform": split.test_neg, "two_hop": split.test_hard}

    rows = {}
    for method in METHODS:
        for mode, by_kind in tuned["links"][method].items():
            for kind, choice in by_kind.items():
                settings = choice["settings"]
                embedding = weighted_cca(
                    views.text, views.links, settings["latent_dim"], settings["weight"]
                )
                if method.endswith("+ views"):
                    embedding = beside_views(
                        embedding, views, settings["text_weight"], settings["link_weight"]
                    )
                fitted = fit_scorer(
                    choice["scorer"],
                    embedding,
                    split,
                    config.predictor_epochs,
                    config.predictor_batch,
                    seed,
                )
                score = fitted[kind][1]
                rows[mode, method, kind] = evaluate(split.test_pos, held_out[kind], score)["auc"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    lines = [
        "Link AUC on the test splits, Bayesian fit / ordinary CCA with the same weighting.",
        "",
    ]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for dataset, count in SEEDS.items():
            seeds = range(FIRST_TEST_SEED, FIRST_TEST_SEED + count)
            runs = list(pool.map(trial, [dataset] * count, seeds))
            bayesian = json.loads(Path(f"results/{dataset}.json").read_text())
            lines += [f"### {dataset}", "", "| Scoring | Method | random | two-hop |"]
            lines.append("|---" * 4 + "|")
            for mode in ("unsupervised", "trained"):
                for method in METHODS:
                    cells = []
                    for kind in NEGATIVES:
                        ours = [r["links"][mode][method][kind]["auc"] for r in bayesian]
                        control = [r[mode, method, kind] for r in runs]
                        cells.append(
                            f"{statistics.mean(ours):.3f} / {statistics.mean(control):.3f}"
                        )
                    lines.append(f"| {mode} | {method} | " + " | ".join(cells) + " |")
            lines.append("")
            print("\n".join(lines), flush=True)
            Path("results/weighting_control.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
