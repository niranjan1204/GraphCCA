"""Turn per-seed results into Markdown tables of mean and standard deviation."""

import statistics

COLUMNS = (("uniform", "random"), ("two_hop", "two-hop"))


def summarise(runs):
    """Return a Markdown report over a list of :func:`graphcca.pipeline.run` results."""
    sections = []
    head = ["Method"] + [f"{m}, {name}" for _, name in COLUMNS for m in ("AUC", "AP")]
    if "links" in runs[0]:
        for mode, by_method in runs[0]["links"].items():
            rows = [
                _row(runs, method, lambda r, m, mode=mode: r["links"][mode][m])
                for method in by_method
            ]
            sections.append((f"Link prediction, {mode}", head, rows))
    if "new_nodes" in runs[0]:
        rows = [
            _row(runs, method, lambda r, m: r["new_nodes"][m]) for method in runs[0]["new_nodes"]
        ]
        sections.append(("Links of new papers, from text alone", head, rows))
    if "classification" in runs[0]:
        rows = [
            [method, _mean_std([r["classification"][method] for r in runs])]
            for method in runs[0]["classification"]
        ]
        sections.append(("Node classification", ["Method", "Test accuracy"], rows))
    if "cca" in runs[0]:
        keys = list(runs[0]["cca"])
        rows = [[r["seed"], *[r["cca"][k] for k in keys]] for r in runs]
        sections.append(("GraphCCA latent dimensions", ["Seed", *keys], rows))
    return "\n".join(_table(*section) for section in sections)


def _row(runs, method, pick):
    return [method] + [
        _mean_std([pick(r, method)[kind][key] for r in runs])
        for kind, _ in COLUMNS
        for key in ("auc", "ap")
    ]


def _table(title, head, rows):
    lines = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _mean_std(values):
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.3f} ± {spread:.3f}"
