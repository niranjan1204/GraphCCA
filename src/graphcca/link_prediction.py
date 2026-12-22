"""Scoring of node pairs and the link-prediction metrics."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

NEGATIVES = ("uniform", "two_hop")
CHECK_EVERY = 10


class MetricPredictor(nn.Module):
    """Cosine similarity after a learned linear map. It starts as plain cosine similarity."""

    def __init__(self, dim):
        super().__init__()
        self.map = nn.Parameter(torch.eye(dim))
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.dropout = nn.Dropout(0.2)

    def encode(self, nodes):
        return nn.functional.normalize(self.dropout(nodes) @ self.map, dim=-1)

    def score(self, left, right):
        return self.scale * (left * right).sum(dim=-1) + self.bias


class TanhPredictor(nn.Module):
    """``f(u) . f(v)`` where ``f`` is one shared tanh layer of half the input width."""

    def __init__(self, dim):
        super().__init__()
        self.layer = nn.Linear(dim, max(dim // 2, 1))
        self.dropout = nn.Dropout(0.2)

    def encode(self, nodes):
        return torch.tanh(self.layer(self.dropout(nodes)))

    def score(self, left, right):
        return (left * right).sum(dim=-1)


def scorer_grid(config, method):
    """The ways of scoring a pair that are tried for ``method``."""
    scorers = [{"kind": "cosine"}]
    if "gae" in method:
        scorers.append({"kind": "dot"})  # the decoder of the graph autoencoder
    search = config.search
    for fraction in search["hard_fraction"]:
        scorers += [
            {"kind": "metric", "rate": rate, "hard_fraction": fraction}
            for rate in search["metric_rate"]
        ]
        if fraction != 0.5:
            scorers.append({"kind": "tanh", "rate": 0.01, "hard_fraction": fraction})
    return scorers


def is_trained(scorer):
    return scorer["kind"] in ("metric", "tanh")


def fit_scorer(scorer, embedding, split, epochs, batch, seed):
    """Return ``{negatives: (validation AUC, score function)}`` for both kinds of negatives.

    A trained predictor keeps, for each kind, the weights with the best validation AUC.
    """
    if not is_trained(scorer):
        build = {"cosine": cosine_scorer, "dot": dot_scorer}[scorer["kind"]]
        score = build(embedding)
        return {kind: (_validation(split, kind, score), score) for kind in NEGATIVES}
    return _train(scorer, embedding, split, epochs, batch, seed)


def _train(scorer, embedding, split, epochs, batch, seed):
    torch.manual_seed(seed)
    num_nodes = len(embedding)
    nodes = torch.tensor(np.asarray(embedding), dtype=torch.float32)
    if scorer["kind"] == "metric":
        nodes = nn.functional.normalize(nodes, dim=1)
        model = MetricPredictor(nodes.shape[1])
    else:
        nodes = nodes * num_nodes / nodes.norm()
        model = TanhPredictor(nodes.shape[1])
    positives = torch.as_tensor(split.train_pos)
    hard_pool = torch.as_tensor(split.train_hard)
    size = min(batch, len(positives))
    hard = int(round(scorer["hard_fraction"] * size))
    optimizer = torch.optim.Adam(model.parameters(), lr=scorer["rate"])

    def logits(encoded, pairs):
        return model.score(encoded[pairs[:, 0]], encoded[pairs[:, 1]])

    def score(pairs):
        model.eval()
        with torch.no_grad():
            return logits(model.encode(nodes), torch.as_tensor(pairs)).numpy()

    best = {kind: (-1.0, None) for kind in NEGATIVES}
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        chosen = positives if size == len(positives) else positives[torch.randperm(len(positives))]
        # Fresh negatives every epoch: random pairs, mixed with training two-hop pairs.
        negatives = torch.cat(
            (
                torch.randint(num_nodes, (size - hard, 2)),
                hard_pool[torch.randint(len(hard_pool), (hard,))],
            )
        )
        # Every node is mapped once per step, however many pairs it appears in.
        encoded = model.encode(nodes)
        loss = (
            nn.functional.softplus(-logits(encoded, chosen[:size])).mean()
            + nn.functional.softplus(logits(encoded, negatives)).mean()
        )
        loss.backward()
        optimizer.step()
        if epoch % CHECK_EVERY == 0 or epoch == epochs:
            for kind in NEGATIVES:
                validation = _validation(split, kind, score)
                if validation > best[kind][0]:
                    state = {k: v.clone() for k, v in model.state_dict().items()}
                    best[kind] = (validation, state)

    def frozen(state):
        def score_with(pairs):
            model.load_state_dict(state)
            return score(pairs)

        return score_with

    return {kind: (value, frozen(state)) for kind, (value, state) in best.items()}


def _validation(split, kind, score):
    negatives = split.val_neg if kind == "uniform" else split.val_hard
    return evaluate(split.val_pos, negatives, score)["auc"]


def cosine_scorer(embedding):
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    unit = embedding / np.where(norms == 0, 1, norms)
    return lambda pairs: np.sum(unit[pairs[:, 0]] * unit[pairs[:, 1]], axis=1)


def dot_scorer(embedding):
    return lambda pairs: np.sum(embedding[pairs[:, 0]] * embedding[pairs[:, 1]], axis=1)


def adamic_adar_scorer(adjacency):
    """Classical neighbourhood heuristic on the training graph; a reference point."""
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    weights = np.zeros_like(degrees)
    weights[degrees > 1] = 1 / np.log(degrees[degrees > 1])

    def score(pairs):
        common = adjacency[pairs[:, 0]].multiply(adjacency[pairs[:, 1]])
        return np.asarray(common @ weights).ravel()

    return score


def labelled_pairs(positives, negatives):
    pairs = np.vstack((positives, negatives))
    labels = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
    return pairs, labels


def evaluate(positives, negatives, scorer):
    pairs, labels = labelled_pairs(positives, negatives)
    scores = scorer(pairs)
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }
