"""Run every baseline with its paper's settings and set the result beside the published one.

python scripts/reproduce.py --jobs 4            # everything
python scripts/reproduce_report.py             # the table of ours beside published

Graph2Gauss was published on other versions of the datasets; pass --g2g-data to check it on
those (citeseer.npz and pubmed.npz from github.com/abojchevski/graph2gauss).
"""

import argparse
import fcntl
import json
import os
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from graphcca import clustering
from graphcca.autoencoder import compress_features, tfidf
from graphcca.baselines.dgi import dgi
from graphcca.baselines.gala import gala
from graphcca.baselines.graph2gauss import energy_scorer, graph2gauss
from graphcca.baselines.node2vec import node2vec
from graphcca.baselines.tadw import tadw
from graphcca.cca import classical_cca
from graphcca.data import load_labels, load_planetoid
from graphcca.deepwalk import linked_deepwalk
from graphcca.embeddings import unit_rows
from graphcca.gae import graph_autoencoder
from graphcca.link_prediction import cosine_scorer, dot_scorer, evaluate
from graphcca.new_node_task import split_nodes
from graphcca.node_task import accuracy
from graphcca.splits import link_pairs, split_edges

DATA = "data/planetoid"
DATASETS = ("cora", "citeseer", "pubmed")
# Methods with no published number on these datasets: our own comparisons.
OURS = ("autoencoder", "autoencoder+links", "deepwalk+links", "concat", "cca")
# The variational models are still improving at the papers' 200 steps, so 1000 is run too.
GRAPH_NETWORKS = (
    "gae*",
    "vgae*",
    "vgae*-1000",
    "gae",
    "vgae",
    "vgae-1000",
    "arga",
    "arvga",
    "arvga-1000",
)
LINK = ("deepwalk", "node2vec", "deepwalk+features", "tadw", *GRAPH_NETWORKS, "gala", *OURS)
NODE = (
    "features",
    "deepwalk",
    "node2vec",
    "deepwalk+features",
    "tadw",
    "gae",
    "vgae",
    "vgae-1000",
    "arga",
    "arvga",
    "arvga-1000",
    "dgi",
    "gala",
    *OURS,
)
PQ = [(p, q) for p in (0.25, 1.0, 4.0) for q in (0.25, 1.0, 4.0)]


def seeds_for(method, dataset, seeds, task="node"):
    """Pubmed and the 1000-step variants are run five times, the slowest methods fewer."""
    if dataset == "pubmed" or method.endswith("-1000"):
        seeds = min(seeds, 5)
    if method == "gala" and task == "link":  # 500 steps, a quarter of the clustering runs
        return min(seeds, 3 if dataset == "pubmed" else 5)
    if method == "gala":
        return min(seeds, 3 if dataset == "cora" else 1)
    return min(seeds, 3) if dataset == "pubmed" and method.startswith("ar") else seeds


def walk_vectors(key, adjacency, seed, p=1.0, q=1.0):
    """node2vec, kept on disk for the run: several methods start from the same vectors."""
    folder = os.environ.get("GRAPHCCA_WALK_CACHE")
    if not folder:
        return node2vec(adjacency, seed, p, q)
    path = Path(folder) / f"{'-'.join(map(str, key))}-{seed}-{p}-{q}.npy"
    with open(f"{path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # another worker may be making the same vectors
        if not path.exists():
            np.save(path, node2vec(adjacency, seed, p, q))
        return np.load(path)


def embed(method, dataset, adjacency, features, split, seed, task, walk):
    """The embedding of one method; ``walk`` is node2vec's ``(p, q)``."""
    words = features.toarray()
    if method == "features":
        return words
    key = (dataset, task)
    if method == "deepwalk":
        return walk_vectors(key, adjacency, seed)
    if method == "node2vec":
        return walk_vectors(key, adjacency, seed, *walk)
    if method == "deepwalk+features":
        return np.hstack((unit_rows(walk_vectors(key, adjacency, seed)), unit_rows(words)))
    if method == "tadw":
        return np.hstack(tadw(adjacency, tfidf(words), seed))
    if method == "dgi":
        return dgi(adjacency, features, seed, dim=256 if dataset == "pubmed" else 512)
    if method == "gala":
        if task == "node":
            return gala(adjacency, features, seed)
        # The reconstruction loss is a sum over every word, so the link loss needs a large
        # weight to count; this one scored best on Citeseer's validation links.
        return gala(adjacency, features, seed, link_weight=1e4, epochs=500)
    if method in OURS:
        return ours(method, adjacency, words, seed, key)
    name, _, epochs = method.partition("-")
    variational = name.startswith(("v", "arv"))
    adversarial = name.startswith("ar")
    default = 2000 if adversarial and dataset == "pubmed" else 200
    return graph_autoencoder(
        split,
        None if name.endswith("*") else features,
        variational,
        hidden=32,
        dim=16,
        epochs=int(epochs or default),
        adversarial=adversarial,
        learning_rate=0.001 if adversarial else 0.01,
        keep="last",
    )


def ours(method, adjacency, words, seed, key):
    """The autoencoder and DeepWalk, alone, trained on citations too, and joined."""
    torch.manual_seed(seed)
    edges, hard = link_pairs(adjacency)
    links = (edges, hard, 1.0, 0.0)
    if method == "deepwalk+links":
        rng = np.random.default_rng(seed)
        return linked_deepwalk(adjacency, 128, 10, 80, rng, seed, links)
    text = compress_features(
        tfidf(words), 64, 30, 256, links=links if method == "autoencoder+links" else None
    )
    if method.startswith("autoencoder"):
        return text
    structure = walk_vectors(key, adjacency, seed)
    if method == "concat":
        return np.hstack((unit_rows(text), unit_rows(structure)))
    return classical_cca(text, structure, 32)


def quiet():
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=FutureWarning)


def link_job(dataset, method, seed, walk=(1.0, 1.0)):
    quiet()
    torch.manual_seed(seed)
    adjacency, features = load_planetoid(dataset, DATA)
    split = split_edges(adjacency, 0.1, 0.05, np.random.default_rng(seed))
    embedding = embed(method, dataset, split.train_adjacency, features, split, seed, "link", walk)
    result = {}
    for name, scorer in (("dot", dot_scorer), ("cosine", cosine_scorer)):
        found = evaluate(split.test_pos, split.test_neg, scorer(embedding))
        result |= {f"{name}_{key}": value for key, value in found.items()}
    result["val_auc"] = evaluate(split.val_pos, split.val_neg, cosine_scorer(embedding))["auc"]
    return result


def node_job(dataset, method, seed, walk=(1.0, 1.0)):
    """Classification and clustering of the same embedding, learned from the whole graph."""
    quiet()
    torch.manual_seed(seed)
    adjacency, features = load_planetoid(dataset, DATA)
    labels = load_labels(dataset, DATA)
    split = split_edges(adjacency, 0.0, 0.05, np.random.default_rng(seed))
    embedding = embed(method, dataset, adjacency, features, split, seed, "node", walk)
    validation, test = accuracy(embedding, labels)
    inputs = embedding
    if method == "features":
        inputs = embedding / np.maximum(embedding.sum(axis=1, keepdims=True), 1)
    result = {"classification": test, "val_classification": validation}
    result["classification_dgi"] = linear_probe(inputs, labels, seed)
    points = embedding
    if method == "features":  # word counts are weighted by rarity before k-means
        points = tfidf(embedding)
    elif method == "gala":
        points = unit_rows(embedding)
    result |= clustering.cluster(points, labels.classes, seed)
    if method == "gala":  # the paper's clustering: spectral, on a nearest-neighbour graph
        spectral = clustering.cluster(unit_rows(embedding), labels.classes, seed, "spectral")
        result |= {f"spectral_{key}": value for key, value in spectral.items()}
    return result


def linear_probe(embedding, labels, seed):
    """DGI's classifier: one linear layer, 100 steps of Adam at 0.01, no tuning."""
    torch.manual_seed(seed)
    inputs = torch.as_tensor(np.asarray(embedding), dtype=torch.float32)
    classes = torch.as_tensor(labels.classes)
    model = torch.nn.Linear(inputs.shape[1], int(classes.max()) + 1)
    torch.nn.init.xavier_uniform_(model.weight)
    torch.nn.init.zeros_(model.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        optimizer.zero_grad()
        scores = model(inputs[labels.train])
        torch.nn.functional.cross_entropy(scores, classes[labels.train]).backward()
        optimizer.step()
    with torch.no_grad():
        found = model(inputs[labels.test]).argmax(dim=1)
    return float((found == classes[labels.test]).float().mean())


def load_g2g(path):
    data = np.load(path, allow_pickle=False)
    adjacency = sp.csr_matrix(
        (data["adj_data"], data["adj_indices"], data["adj_indptr"]), data["adj_shape"]
    )
    features = sp.csr_matrix(
        (data["attr_data"], data["attr_indices"], data["attr_indptr"]), data["attr_shape"]
    )
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float64).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency, features


def g2g_job(folder, dataset, task, seed):
    quiet()
    adjacency, features = load_g2g(Path(folder) / f"{dataset}.npz")
    hops = {"citeseer": 3, "pubmed": 2}[dataset]
    if task == "link":
        # Their split leaves every node a training edge, which is worth about five points.
        split = split_edges(adjacency, 0.1, 0.05, np.random.default_rng(seed), keep_every_node=True)
        mean, variance = graph2gauss(
            split.train_adjacency,
            features,
            seed,
            max_hops=hops,
            validation=(split.val_pos, split.val_neg),
        )
        return evaluate(split.test_pos, split.test_neg, energy_scorer(mean, variance))
    # New nodes: a tenth of the papers are hidden and placed by their words alone.
    hidden = split_nodes(adjacency, 0.1, np.random.default_rng(seed))
    known = split_edges(hidden.known_adjacency, 0.0, 0.05, np.random.default_rng(seed))
    mean, variance = graph2gauss(
        known.train_adjacency,
        features,
        seed,
        max_hops=hops,
        validation=(known.val_pos, known.val_neg),
        hidden_nodes=hidden.new,
    )
    return evaluate(hidden.positives, hidden.uniform, energy_scorer(mean, variance))


def tuning_jobs(args):
    """node2vec's walk parameters, each pair tried once per dataset and task."""
    for dataset in args.datasets:
        for task, function in (("link", link_job), ("node", node_job)):
            for walk in PQ:
                yield ("tune", dataset, task, *walk), (function, dataset, "node2vec", 0, walk)


def chosen_walks(args, results):
    """The ``(p, q)`` with the best validation score."""
    walks = {}
    for dataset in args.datasets:
        for task, score in (("link", "val_auc"), ("node", "val_classification")):
            walks[task, dataset] = max(
                PQ, key=lambda walk: results[("tune", dataset, task, *walk)][score]
            )
    return walks


def jobs(args, walks):
    for dataset in args.datasets:
        for seed in range(args.seeds):
            for task, function, methods in (("link", link_job, LINK), ("node", node_job, NODE)):
                for method in methods:
                    if seed < seeds_for(method, dataset, args.seeds, task):
                        job = (function, dataset, method, seed, walks[task, dataset])
                        yield (task, dataset, method, seed), job
            if args.g2g_data and dataset != "cora" and seed < seeds_for("", dataset, args.seeds):
                for task in ("link", "inductive"):
                    key = ("g2g", dataset, task, seed)
                    yield key, (g2g_job, args.g2g_data, dataset, task, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--g2g-data")
    parser.add_argument("--out", default="results/reproduction")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = out / "runs.jsonl"
    results = {}
    if runs.exists():
        for line in runs.read_text().splitlines():
            record = json.loads(line)
            results[tuple(record["key"])] = record["result"]

    def run(pool, wanted):
        pending = [(key, job) for key, job in wanted if key not in results]
        # One seed of everything first, so that partial tables are already complete.
        pending.sort(
            key=lambda item: (
                item[0][0] != "tune",
                item[0][2] == "gala",  # slowest last
                item[0][3],
                item[0][1] == "pubmed",
                item[0][2] not in ("deepwalk", "node2vec"),  # others reuse their vectors
            )
        )
        print(len(pending), "runs to do", flush=True)
        started = time.time()
        futures = {pool.submit(*job): key for key, job in pending}
        with runs.open("a") as handle:
            for number, future in enumerate(as_completed(futures), 1):
                key = futures[future]
                try:
                    results[key] = future.result()
                except Exception as error:  # one failed method must not stop the rest
                    print("FAILED", key, repr(error), flush=True)
                    continue
                handle.write(json.dumps({"key": key, "result": results[key]}) + "\n")
                handle.flush()
                if number % 20 == 0:
                    minutes = (time.time() - started) / 60
                    print(f"{number}/{len(pending)} after {minutes:.0f} min", flush=True)

    with tempfile.TemporaryDirectory() as cache:
        os.environ["GRAPHCCA_WALK_CACHE"] = cache  # read by the worker processes
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            run(pool, list(tuning_jobs(args)))
            run(pool, list(jobs(args, chosen_walks(args, results))))
    print("done", flush=True)


if __name__ == "__main__":
    main()
