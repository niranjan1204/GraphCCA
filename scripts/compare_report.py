"""Build the tables from the runs of ``compare.py``.

python scripts/compare_report.py

Writes the per-seed results to results/<dataset>.json, a table of every method to
results/<dataset>.md, and GraphCCA against the best baseline to results/comparison.md.
"""

import argparse
import json
import statistics
from pathlib import Path

from graphcca.cli import FIRST_TEST_SEED
from graphcca.report import summarise

DATASETS = ("cora", "citeseer", "pubmed")
# Fixed before the test runs, so that the variant is not picked by its test score.
GRAPHCCA = "graphcca shared + views"
GRAPHCCA_NEW = "graphcca shared + text"
# Variants of the model itself, which are not baselines. The last is its ablation.
NOT_BASELINES = (
    "graphcca",
    "graphcca + views",
    "graphcca + text",
    "graphcca shared",
    GRAPHCCA,
    GRAPHCCA_NEW,
    "classical cca + views",
)
LEVEL = 0.005


def load(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return {tuple(r["key"]): r["result"] for r in records}


def merge(results, dataset):
    """One dictionary per test seed, in the form :func:`graphcca.report.summarise` reads."""
    runs = []
    for index in range(100):
        links = results.get(("ours", dataset, "links", index))
        nodes = results.get(("ours", dataset, "nodes", index))
        if links is None or nodes is None:
            continue
        run = {
            "seed": FIRST_TEST_SEED + index,
            "links": links["links"],
            "new_nodes": links["new_nodes"],
            "classification": {m: v["classification"] for m, v in nodes.items()},
            "clustering": {m: {k: v[k] for k in ("acc", "nmi", "ari")} for m, v in nodes.items()},
            "cca": links["cca"],
        }
        for key, value in results.items():
            if key[:2] != ("test", dataset) or key[4] != index:
                continue
            _, _, task, method, _ = key
            if task == "links":
                for mode, by_kind in value.items():
                    run["links"][mode][method] = by_kind
            elif task == "new_nodes":
                run["new_nodes"][method] = value
            else:
                run["classification"][method] = value["classification"]
                run["clustering"][method] = {k: value[k] for k in ("acc", "nmi", "ari")}
        runs.append(run)
    return runs


def settings_of(run):
    """``{setting: {method: value}}`` for every way of comparing in one run."""
    table = {}
    for mode, by_method in run["links"].items():
        for kind, name in (("uniform", "random"), ("two_hop", "two-hop")):
            table[f"Links, {mode}, {name}"] = {m: v[kind]["auc"] for m, v in by_method.items()}
    for kind, name in (("uniform", "random"), ("two_hop", "two-hop")):
        table[f"New papers, {name}"] = {m: v[kind]["auc"] for m, v in run["new_nodes"].items()}
    table["Classification (accuracy)"] = run["classification"]
    table["Clustering (NMI)"] = {m: v["nmi"] for m, v in run["clustering"].items()}
    return table


def head_to_head(runs):
    """``[(setting, ours, best name, best, wins, splits, rank, methods)]``."""
    tables = [settings_of(run) for run in runs]
    rows = []
    for setting in tables[0]:
        ours = GRAPHCCA_NEW if setting.startswith("New") else GRAPHCCA
        names = {name for table in tables for name in table[setting]}
        # A baseline run on fewer splits is compared with GraphCCA on those same splits.
        paired = {
            name: [(t[setting][ours], t[setting][name]) for t in tables if name in t[setting]]
            for name in names
            if name not in NOT_BASELINES
        }
        lead = {name: statistics.mean(b - a for a, b in pairs) for name, pairs in paired.items()}
        best = max(lead, key=lead.get)
        mine, theirs = (statistics.mean(values) for values in zip(*paired[best], strict=True))
        wins = sum(a > b for a, b in paired[best])
        rank = 1 + sum(value > 0 for value in lead.values())
        rows.append((setting, mine, best, theirs, wins, len(paired[best]), rank, len(lead) + 1))
    return rows


def verdict(ours, best):
    if ours > best + LEVEL:
        return "ahead"
    return "behind" if ours < best - LEVEL else "level"


def report(results):
    lines = [
        "# GraphCCA against every baseline on the same splits",
        "",
        "GraphCCA is `graphcca shared + views` (for new papers, `+ text`). The baseline shown is",
        "the one furthest ahead of GraphCCA on test, which favours the baselines. Both means are",
        "over the splits that baseline ran on. *Splits won* counts those where GraphCCA scores",
        f"above it. Means within {LEVEL} are level.",
    ]
    count = {"ahead": 0, "level": 0, "behind": 0}
    for dataset in DATASETS:
        runs = merge(results, dataset)
        if not runs:
            continue
        lines += ["", f"## {dataset} ({len(runs)} test splits)", ""]
        lines += ["| Setting | GraphCCA | Best baseline | | Splits won | GraphCCA's rank |"]
        lines += ["|---|---|---|---|---|---|"]
        for setting, ours, best, value, wins, splits, rank, total in head_to_head(runs):
            found = verdict(ours, value)
            count[found] += 1
            lines.append(
                f"| {setting} | {ours:.3f} | {value:.3f} {best} | {found} | {wins} of {splits} "
                f"| {rank} of {total} |"
            )
    total = sum(count.values())
    lines.insert(
        6,
        f"\nOf {total} settings GraphCCA is ahead in {count['ahead']}, level in {count['level']} "
        f"and behind in {count['behind']}.",
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", default="results/comparison/runs.jsonl")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    results, out = load(args.runs), Path(args.out)
    for dataset in DATASETS:
        runs = merge(results, dataset)
        if runs:
            (out / f"{dataset}.json").write_text(json.dumps(runs, indent=2) + "\n")
            (out / f"{dataset}.md").write_text(summarise(runs))
    (out / "comparison.md").write_text(report(results))
    print((out / "comparison.md").read_text())


if __name__ == "__main__":
    main()
