"""Choose every setting on validation data, the same way for every method.

First the two views are chosen by how well each does on its own, so that no combining method
picks its own inputs. Then each method's settings are chosen separately for each task.
"""

import json
from itertools import product
from statistics import mean

import numpy as np
import torch

from graphcca import link_task, new_node_task, node_task
from graphcca.autoencoder import tfidf
from graphcca.data import load_labels, load_planetoid
from graphcca.embeddings import link_view, linked_link_view, linked_text_view, text_view
from graphcca.link_prediction import NEGATIVES, cosine_scorer, evaluate, is_trained
from graphcca.splits import split_edges

VIEW_KEYS = {
    "text": ("text_dim", "text_noise"),
    "links": ("node_dim", "skip_gram", "word2vec_epochs"),
}
# Chosen after the plain views, with their settings in place, and in the same way.
LINKED_KEYS = {
    "linked text": ("text_link_loss", "text_link_hard"),
    "linked links": ("walk_link_loss", "walk_link_hard"),
}


def view_candidates(config, view_keys=VIEW_KEYS):
    """``[(view, values), ...]`` for every setting of each view."""
    candidates = []
    for view, keys in view_keys.items():
        for values in product(*(config.search[k] for k in keys)):
            settings = dict(zip(keys, values, strict=True))
            # Without a citation loss the share of its negatives changes nothing.
            if view in LINKED_KEYS and not values[0] and values[1] != config.search[keys[1]][0]:
                continue
            candidates.append((view, settings))
    return candidates


def validate_view(config, candidate, seed):
    """Validation AUC of one view alone, averaged over both kinds of negative pairs."""
    torch.set_num_threads(1)
    view, values = candidate
    config = config.with_values(values)
    adjacency, features = load_planetoid(config.dataset, config.data_dir)
    split = split_edges(
        adjacency, config.test_fraction, config.val_fraction, np.random.default_rng(seed)
    )
    if view == "text":
        embedding = text_view(config, tfidf(features.toarray()), seed)
    elif view == "links":
        embedding = link_view(config, split.train_adjacency, seed)
    elif view == "linked text":
        embedding = linked_text_view(
            config,
            tfidf(features.toarray()),
            split.train_adjacency,
            split.train_hard,
            seed,
        )
    else:
        embedding = linked_link_view(config, split.train_adjacency, split.train_hard, seed)
    score = cosine_scorer(embedding)
    return mean(
        evaluate(split.val_pos, negatives, score)["auc"]
        for negatives in (split.val_neg, split.val_hard)
    )


def _choose_views(config, view_keys, pool, seeds):
    candidates = view_candidates(config, view_keys)
    jobs = {
        (i, s): pool.submit(validate_view, config, c, s)
        for i, c in enumerate(candidates)
        for s in seeds
    }
    scores = [mean(jobs[i, s].result() for s in seeds) for i in range(len(candidates))]
    chosen, table = {}, []
    for view in view_keys:
        rows = [(score, c[1]) for score, c in zip(scores, candidates, strict=True) if c[0] == view]
        chosen |= max(rows, key=lambda r: r[0])[1]
        table += [{"view": view, "settings": c, "val": score} for score, c in rows]
    return chosen, table


def validate_methods(config, task, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    adjacency, features = load_planetoid(config.dataset, config.data_dir)
    if task == "links":
        return link_task.validate(config, adjacency, features, seed)
    if task == "new_nodes":
        return new_node_task.validate(config, adjacency, features, seed)
    labels = load_labels(config.dataset, config.data_dir)
    return node_task.validate(config, adjacency, features, labels, seed)


def tune(config, pool, report=print):
    """Return ``{"views": ..., "links": ..., "new_nodes": ..., "classification": ...}``."""
    seeds = range(config.tune_seeds)
    views, table = {}, []
    for view_keys in (VIEW_KEYS, LINKED_KEYS):
        chosen, rows = _choose_views(config, view_keys, pool, seeds)
        report(f"views: {chosen}")
        config = config.with_values(chosen)
        views |= chosen
        table += rows

    jobs = {
        (t, s): pool.submit(validate_methods, config, t, s)
        for t in ("new_nodes", "classification", "links")
        for s in seeds
    }
    records = {}
    for (task, seed), job in jobs.items():
        records.setdefault(task, []).append(job.result())
        report(f"validated {task}, seed {seed}")
    return {
        "views": views,
        "view_scores": table,
        "links": select_links(records["links"]),
        "new_nodes": select_new_nodes(records["new_nodes"]),
        "classification": select_classification(records["classification"]),
    }


def average(runs):
    """Mean validation value of each candidate over the seeds, in the order of the first."""
    merged = {}
    for run in runs:
        for record in run:
            key = json.dumps({k: v for k, v in record.items() if k != "val"}, sort_keys=True)
            merged.setdefault(key, []).append(record["val"])
    out = []
    for key, values in merged.items():
        record = json.loads(key)
        if isinstance(values[0], dict):
            record["val"] = {k: mean(v[k] for v in values) for k in values[0]}
        else:
            record["val"] = mean(values)
        out.append(record)
    return out


def select_links(runs):
    """``{method: {mode: {negatives: {settings, scorer, val}}}}``."""
    chosen = {}
    records = average(runs)
    for method in dict.fromkeys(r["method"] for r in records):
        own = [r for r in records if r["method"] == method]
        for mode in link_task.MODES:
            # The trained mode may still pick an untrained scorer if it validates better.
            allowed = [r for r in own if mode == "trained" or not is_trained(r["scorer"])]
            for kind in NEGATIVES:
                best = max(allowed, key=lambda r: r["val"][kind])
                chosen.setdefault(method, {}).setdefault(mode, {})[kind] = {
                    "settings": best["settings"],
                    "scorer": best["scorer"],
                    "val": round(best["val"][kind], 4),
                }
    return chosen


def select_new_nodes(runs):
    """``{method: {negatives: settings}}``."""
    records = average(runs)
    return {
        method: {
            kind: max((r for r in records if r["method"] == method), key=lambda r: r["val"][kind])[
                "settings"
            ]
            for kind in NEGATIVES
        }
        for method in dict.fromkeys(r["method"] for r in records)
    }


def select_classification(runs):
    """``{method: settings}``."""
    records = average(runs)
    return {
        method: max((r for r in records if r["method"] == method), key=lambda r: r["val"])[
            "settings"
        ]
        for method in dict.fromkeys(r["method"] for r in records)
    }
