"""One seeded test run: the three tasks on one dataset with the settings already chosen."""

import time

import torch

from graphcca import link_task, new_node_task, node_task
from graphcca.data import load_labels, load_planetoid

TASKS = ("links", "new_nodes", "classification")


def run(config, tuned, seed, tasks=TASKS):
    torch.set_num_threads(1)
    started = time.time()
    config = config.with_values(tuned["views"])
    adjacency, features = load_planetoid(config.dataset, config.data_dir)
    result = {"seed": seed}
    if "links" in tasks:
        torch.manual_seed(seed)
        result["links"], result["cca"] = link_task.test(
            config, adjacency, features, seed, tuned["links"]
        )
    if "new_nodes" in tasks:
        torch.manual_seed(seed)
        result["new_nodes"] = new_node_task.test(
            config, adjacency, features, seed, tuned["new_nodes"]
        )
    if "classification" in tasks:
        torch.manual_seed(seed)
        labels = load_labels(config.dataset, config.data_dir)
        result["classification"] = node_task.test(
            config, adjacency, features, labels, seed, tuned["classification"]
        )
    result["seconds"] = round(time.time() - started, 1)
    return result
