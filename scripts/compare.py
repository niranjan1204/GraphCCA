"""Run GraphCCA and every baseline on the same splits.

python scripts/compare.py --jobs 4

The baselines' settings are chosen on the tuning seeds and saved in configs/tuned/; GraphCCA's
were chosen on the same seeds by ``python -m graphcca tune``. Then everything is tested on the
splits from seed 300 on. Each finished piece is saved, so a stopped run carries on where it was.
Afterwards ``scripts/compare_report.py`` builds the tables.
"""

import argparse
import heapq
import json
import os
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import count
from multiprocessing import get_context
from pathlib import Path

import torch

from graphcca import compared, node_task
from graphcca.cli import FIRST_TEST_SEED
from graphcca.config import Config
from graphcca.data import load_labels, load_planetoid
from graphcca.pipeline import run
from graphcca.tuning import select_classification, select_links, select_new_nodes

DATASETS = ("cora", "citeseer", "pubmed")
TASKS = ("links", "new_nodes", "classification")
SEEDS = {"cora": 10, "citeseer": 10, "pubmed": 5}
# These two take minutes per split, so they are tested on the first few splits only.
SLOW = ("gala", "arvga")
SLOW_SEEDS = {"cora": 5, "citeseer": 3, "pubmed": 3}
RUNS = Path("results/comparison/runs.jsonl")


def tuned_file(dataset):
    return Path("configs/tuned") / f"{dataset}.json"


def chosen_file(dataset):
    return Path("configs/tuned") / f"{dataset}_baselines.json"


def load(dataset):
    """``(config with the chosen views, GraphCCA's choices, adjacency, features, labels)``."""
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=FutureWarning)
    tuned = json.loads(tuned_file(dataset).read_text())
    config = Config.load(f"configs/{dataset}.json").with_values(tuned["views"])
    adjacency, features = load_planetoid(dataset, config.data_dir)
    return config, tuned, adjacency, features, load_labels(dataset, config.data_dir)


def tune_job(dataset, task, method, settings, seed):
    config, _, adjacency, features, labels = load(dataset)
    words = features.toarray()
    return compared.validate(config, adjacency, words, labels, task, method, settings, seed)


def test_job(dataset, task, method, chosen, seed):
    config, _, adjacency, features, labels = load(dataset)
    words = features.toarray()
    return compared.test(config, adjacency, words, labels, task, method, chosen, seed)


def ours_job(dataset, seed):
    """GraphCCA and its views on both link tasks."""
    _, tuned, *_ = load(dataset)
    config = Config.load(f"configs/{dataset}.json")
    return run(config, tuned, seed, ("links", "new_nodes"))


def ours_node_job(dataset, seed):
    """GraphCCA and its views on classification and clustering."""
    config, tuned, adjacency, features, labels = load(dataset)
    torch.manual_seed(seed)
    embed = node_task._embedder(config, adjacency, features, seed)
    return {
        method: compared.classify_and_cluster(embed(method, settings), labels, seed)
        for method, settings in tuned["classification"].items()
    }


def choose(dataset, config, results):
    """The settings and scorer of every baseline with the best mean validation score."""
    records = {task: [[] for _ in range(config.tune_seeds)] for task in TASKS}
    for key, value in results.items():
        if key[0] == "tune" and key[1] == dataset:
            records[key[2]][key[5]] += value
    select = {
        "links": select_links,
        "new_nodes": select_new_nodes,
        "classification": select_classification,
    }
    return {task: select[task](records[task]) for task in TASKS}


def tuning_jobs(dataset, config):
    for seed in range(config.tune_seeds):
        for task in TASKS:
            for method in compared.methods(task):
                for settings in compared.grid(config, method, task):
                    key = ("tune", dataset, task, method, json.dumps(settings), seed)
                    yield key, (tune_job, dataset, task, method, settings, seed)


def testing_jobs(dataset, chosen):
    for seed in range(SEEDS[dataset]):
        for task in TASKS:
            for method in compared.methods(task):
                if method in SLOW and seed >= SLOW_SEEDS[dataset]:
                    continue
                key = ("test", dataset, task, method, seed)
                entry = chosen[task][method]
                job = (test_job, dataset, task, method, entry, FIRST_TEST_SEED + seed)
                yield key, job


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            record = json.loads(line)
            results[tuple(record["key"])] = record["result"]

    queue, order, failed = [], count(), []
    waiting = {}  # dataset -> tuning keys not finished yet

    def add(dataset, key, job, stage):
        if key not in results:
            # Finish one dataset before the next; test runs go seed by seed.
            priority = (args.datasets.index(dataset), stage, next(order))
            heapq.heappush(queue, (priority, key, job))

    def add_tests(dataset, config):
        chosen = choose(dataset, config, results)
        chosen_file(dataset).write_text(json.dumps(chosen, indent=1) + "\n")
        for key, job in testing_jobs(dataset, chosen):
            add(dataset, key, job, 2)

    configs = {}
    for dataset in args.datasets:
        configs[dataset] = config = load(dataset)[0]
        for seed in range(SEEDS[dataset]):
            first = FIRST_TEST_SEED + seed
            add(dataset, ("ours", dataset, "links", seed), (ours_job, dataset, first), 0)
            add(dataset, ("ours", dataset, "nodes", seed), (ours_node_job, dataset, first), 0)
        jobs = list(tuning_jobs(dataset, config))
        waiting[dataset] = {key for key, _ in jobs if key not in results}
        for key, job in jobs:
            add(dataset, key, job, 1)
        if not waiting[dataset]:
            add_tests(dataset, config)

    started, finished, running = time.time(), 0, {}
    with (
        ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool,
        RUNS.open("a") as handle,
    ):
        while queue or running:
            while queue and len(running) < args.jobs:
                _, key, job = heapq.heappop(queue)
                running[pool.submit(*job)] = (key, time.time())
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                key, began = running.pop(future)
                finished += 1
                try:
                    results[key] = future.result()
                except Exception as error:  # one failed method must not stop the rest
                    failed.append(key)
                    print("FAILED", key, repr(error), flush=True)
                    continue
                record = {"key": key, "result": results[key], "seconds": time.time() - began}
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                minutes = (time.time() - started) / 60
                print(f"{finished} done, {len(queue)} queued, {minutes:.0f} min", flush=True)
                if key[0] == "tune":
                    left = waiting[key[1]]
                    left.discard(key)
                    if not left:
                        add_tests(key[1], configs[key[1]])
    print("done" if not failed else f"done, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main()
