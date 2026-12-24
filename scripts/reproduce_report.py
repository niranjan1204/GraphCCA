"""Set the runs of ``reproduce.py`` beside the published numbers.

python scripts/reproduce_report.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

DATASETS = ("cora", "citeseer", "pubmed")
# A mean counts as reproducing a published number if it is this close to it, in points.
TOLERANCE = 2.0

VGAE = "Kipf and Welling 2016"
ARGA = "Pan et al. 2018"
DGI = "Velickovic et al. 2019"
GALA = "Park et al. 2019"
G2G = "Bojchevski and Guennemann 2018"


def per_dataset(*values):
    return dict(zip(DATASETS, values, strict=True))


# Link prediction AUC and AP, 85/5/10 split of the edges.
LINK = {
    "deepwalk": (VGAE, per_dataset((83.1, 85.0), (80.5, 83.6), (84.4, 84.1))),
    "gae*": (VGAE, per_dataset((84.3, 88.1), (78.7, 84.1), (82.2, 87.4))),
    "vgae*": (VGAE, per_dataset((84.0, 87.7), (78.9, 84.1), (82.7, 87.5))),
    "gae": (VGAE, per_dataset((91.0, 92.0), (89.5, 89.9), (96.4, 96.5))),
    "vgae": (VGAE, per_dataset((91.4, 92.6), (90.8, 92.0), (94.4, 94.7))),
    "arga": (ARGA, per_dataset((92.4, 93.2), (91.9, 93.0), (96.8, 97.1))),
    "arvga": (ARGA, per_dataset((92.4, 92.6), (92.4, 93.0), (96.5, 96.8))),
    "gala": (GALA, {"citeseer": (94.4, 94.8)}),
}
# Classification accuracy on the public split.
CLASSIFICATION = {
    "features": (DGI, per_dataset(47.9, 49.3, 69.1)),
    "deepwalk": (DGI, per_dataset(67.2, 43.2, 65.3)),
    "deepwalk+features": (DGI, per_dataset(70.7, 51.4, 74.3)),
    "gae": ("GATE, Salehi and Davulcu 2019", per_dataset(81.8, 69.2, 78.2)),
    "vgae": ("GATE, Salehi and Davulcu 2019", per_dataset(72.4, 55.7, 71.6)),
    "dgi": (DGI, per_dataset(82.3, 71.8, 76.8)),
}
# Clustering accuracy, NMI and ARI.
CLUSTERING = {
    "features": (
        ARGA,
        per_dataset((49.2, 32.1, 23.0), (54.0, 30.5, 27.9), (59.5, 31.5, 28.2)),
    ),
    "deepwalk": (ARGA, {"cora": (48.4, 32.7, 24.3), "citeseer": (33.7, 8.8, 9.2)}),
    "tadw": (ARGA, {"cora": (56.0, 44.1, 33.2), "citeseer": (45.5, 29.1, 22.8)}),
    "gae": (ARGA, per_dataset((59.6, 42.9, 34.7), (40.8, 17.6, 12.4), (68.6, 29.6, 30.5))),
    "vgae": (ARGA, per_dataset((60.9, 43.6, 34.6), (34.4, 15.6, 9.3), (68.9, 31.1, 30.2))),
    "arga": (ARGA, per_dataset((64.0, 44.9, 35.2), (57.3, 35.0, 34.1), (68.1, 27.6, 29.1))),
    "arvga": (ARGA, {"cora": (63.8, 45.0, 37.4), "citeseer": (54.4, 26.1, 24.5)}),
    "gala": (
        GALA,
        per_dataset((74.6, 57.7, 53.2), (69.3, 44.1, 44.6), (69.4, 32.7, 32.1)),
    ),
}
# Graph2Gauss on its authors' own versions of the datasets.
G2G_PUBLISHED = {
    ("link", "citeseer"): (96.09, 96.16),
    ("link", "pubmed"): (97.42, 97.85),
    ("inductive", "citeseer"): (88.58, 88.31),
    ("inductive", "pubmed"): (92.22, 90.45),
}
# The score each method's paper ranks pairs by; DeepWalk's matches the cosine, not the dot.
DOT = ("gae", "vgae", "arga", "arvga", "gala")


# What is not as the paper has it, and what was found when a number did not come out.
NOTES = """## Where this departs from the papers

| method | departure |
|---|---|
| VGAE, ARVGA | Also run with 1000 training steps (`-1000`). At the papers' 200 they are still improving. |
| ARGA, ARVGA | Five reconstruction steps to each discriminator step. The authors' code could not be read, so this and the discriminator's widths are from memory of it. |
| GAE family | Above 5000 nodes (Pubmed) a random sample of unlinked pairs stands in for all of them. |
| GALA | Layer widths 256 and 128 are our choice; the paper's supplement was not available. The link loss is weighted 10000 (chosen on Citeseer's validation links) and trained 500 steps; clustering trains 2000, once each on Citeseer and Pubmed. Clustering with k-means is shown too (`gala-kmeans`). |
| Graph2Gauss | Runs on its authors' copies of Citeseer and Pubmed, made undirected, and scores a pair by the divergence averaged over both directions. 3 hops on Citeseer and 2 on Pubmed. |
| TADW | No published number for this link task; its clustering numbers are compared. |

## Gaps that were traced

- **DeepWalk link prediction on Citeseer and Pubmed.** A 10% test split leaves many papers with no
  training link (32% of held-out Citeseer links and 24% of Pubmed links touch one in the first
  split). DeepWalk has nothing for them. Between papers that keep a link, AUC is 89.9 and 92.2, above
  the published 80.5 and 84.4. How the VGAE authors scored such papers is not stated.
- **Graph2Gauss link prediction.** With a plain random split it is 4 to 5 points short. Its authors'
  split leaves every paper at least one training link; with that split Citeseer matches and Pubmed
  is about 2 points short.
- **K-means on words.** Comes near the published number only once word counts are weighted by rarity
  (tf-idf); on raw counts it is far lower on Cora and Citeseer. Weighted, Citeseer is 9 points above.

## Gaps that are not explained

- **GAE classification with DGI's classifier** (Cora, Citeseer). The table these numbers come from
  does not state the GAE settings.
- **GALA clustering.** Its layer widths are not known. Other word weightings on Citeseer did not
  close the gap.
- **ARGA clustering on Pubmed**, **ARVGA link prediction on Citeseer** (just short at 1000 steps)
  and **Graph2Gauss link prediction on Pubmed**.
- **Clustering on Citeseer** is far above the published GAE, VGAE, DeepWalk and TADW numbers.
"""  # noqa: E501


def load(path):
    runs = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        key = record["key"]
        if key[0] != "tune":
            group = (key[0], key[1], key[2])
            runs.setdefault(group, []).append(record["result"])
    return runs


def summary(results, name):
    values = 100 * np.array([r[name] for r in results])
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def cell(results, name, published):
    mean, spread = summary(results, name)
    text = f"{mean:.1f} ± {spread:.1f}"
    if published is None:
        return text, None
    return f"{text} ({published:.1f}, {mean - published:+.1f})", mean - published


def base(method):
    """The method a longer-trained variant such as ``vgae-1000`` belongs to."""
    return method.partition("-")[0]


def table(title, runs, task, published, metrics, lines, verdicts):
    """``metrics`` is ``[(header, function of method to result name)]``."""
    methods = sorted({m for t, _, m in runs if t == task}, key=_order)
    lines += [f"## {title}", ""]
    for dataset in DATASETS:
        header = " | ".join(name for name, _ in metrics)
        lines += [f"### {dataset}", "", f"| method | runs | {header} |"]
        lines += ["|---" * (len(metrics) + 2) + "|"]
        for method in methods:
            results = runs.get((task, dataset, method))
            if not results:
                continue
            source, numbers = published.get(base(method), (None, {}))
            reference = numbers.get(dataset)
            if reference is not None and not isinstance(reference, tuple):
                reference = (reference,)
            cells = []
            for index, (_, name_of) in enumerate(metrics):
                name = name_of(method)
                if name not in results[0]:
                    cells.append("")
                    continue
                expected = (
                    None if reference is None or index >= len(reference) else reference[index]
                )
                text, gap = cell(results, name, expected)
                cells.append(text)
                if index == 0 and gap is not None:
                    verdicts.append((title, dataset, method, gap, source))
            lines.append(f"| {method} | {len(results)} | {' | '.join(cells)} |")
        lines.append("")


def _order(method):
    names = [*LINK, *CLASSIFICATION, *CLUSTERING]
    return (names.index(base(method)) if base(method) in names else len(names), method)


def report(runs):
    lines, verdicts = [], []

    def scorer(method):
        return "dot" if method.split("-")[0].rstrip("*") in DOT else "cosine"

    table(
        "Link prediction",
        runs,
        "link",
        LINK,
        [
            ("AUC", lambda m: f"{scorer(m)}_auc"),
            ("AP", lambda m: f"{scorer(m)}_ap"),
        ],
        lines,
        verdicts,
    )
    table(
        "Node classification, DGI's classifier",
        runs,
        "node",
        CLASSIFICATION,
        [("accuracy", lambda m: "classification_dgi")],
        lines,
        verdicts,
    )
    table(
        "Node classification, logistic regression tuned on validation (ours)",
        runs,
        "node",
        {},
        [("accuracy", lambda m: "classification")],
        lines,
        verdicts,
    )
    spectral = lambda name: lambda m: f"spectral_{name}" if m == "gala" else name  # noqa: E731
    k_means = {m: r for m, r in runs.items() if m[0] == "node" and m[2] == "gala"}
    runs = runs | {("node", d, "gala-kmeans"): r for (_, d, _), r in k_means.items()}
    table(
        "Node clustering",
        runs,
        "node",
        CLUSTERING,
        [("ACC", spectral("acc")), ("NMI", spectral("nmi")), ("ARI", spectral("ari"))],
        lines,
        verdicts,
    )
    g2g = [key for key in runs if key[0] == "g2g"]
    if g2g:
        lines += ["## Graph2Gauss on its authors' data", ""]
        lines += ["| task | dataset | runs | AUC | AP |", "|---|---|---|---|---|"]
        for _, dataset, task in sorted(g2g, key=lambda k: (k[2], k[1])):
            results = runs["g2g", dataset, task]
            expected = G2G_PUBLISHED[task, dataset]
            auc, gap = cell(results, "auc", expected[0])
            ap, _ = cell(results, "ap", expected[1])
            lines.append(f"| {task} | {dataset} | {len(results)} | {auc} | {ap} |")
            verdicts.append((f"Graph2Gauss {task}", dataset, "graph2gauss", gap, G2G))
        lines.append("")

    # A variant is shown beside the paper's setting, not counted as another published number.
    longer = {(t, d, base(m)): g for t, d, m, g, _ in verdicts if m != base(m)}
    verdicts = [v for v in verdicts if v[2] == base(v[2])]
    close = [v for v in verdicts if abs(v[3]) <= TOLERANCE]
    above = [v for v in verdicts if v[3] > TOLERANCE]
    short = [v for v in verdicts if v[3] < -TOLERANCE]
    head = [
        "# Reproduction of the published baselines",
        "",
        "Each cell is our mean ± standard deviation over the runs, then (published, difference).",
        f"Of {len(verdicts)} published numbers (first metric of each table), {len(close)} are "
        f"matched within {TOLERANCE:.0f} points, ours is higher on {len(above)} and lower on "
        f"{len(short)}.",
    ]
    for title, found in (("Lower than published", short), ("Higher than published", above)):
        head += [
            "",
            f"## {title}",
            "",
            "| task | dataset | method | difference | 1000 steps or k-means | source |",
            "|---|---|---|---|---|---|",
        ]
        for t, d, m, g, s in found:
            other = longer.get((t, d, m))
            other = "" if other is None else f"{other:+.1f}"
            head.append(f"| {t} | {d} | {m} | {g:+.1f} | {other} | {s} |")
    return "\n".join([*head, "", NOTES, *lines])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", default="results/reproduction/runs.jsonl")
    parser.add_argument("--out", default="results/reproduction.md")
    args = parser.parse_args()
    Path(args.out).write_text(report(load(args.runs)) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
