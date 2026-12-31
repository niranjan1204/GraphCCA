import numpy as np
import pytest

from graphcca import compared
from graphcca.config import Config
from graphcca.data import load_labels, load_planetoid
from graphcca.tuning import select_classification, select_links, select_new_nodes


@pytest.fixture(scope="module")
def cora():
    adjacency, features = load_planetoid("cora", "data/planetoid")
    config = Config(dataset="cora", predictor_epochs=10, search={"hard_fraction": [0.0]})
    search = Config(dataset="cora").search | config.search
    config = config.with_values({"search": search})
    return config, adjacency, features.toarray(), load_labels("cora", "data/planetoid")


def test_nothing_held_out_reaches_a_method(cora):
    config, adjacency, words, _ = cora
    data = compared._link_data(config, adjacency, words, 0)
    held_out = np.vstack((data.split.val_pos, data.split.test_pos))
    assert not np.asarray(data.adjacency[held_out[:, 0], held_out[:, 1]]).any()

    nodes = compared._test_nodes(config, adjacency, 0)
    data = compared._new_node_data(config, nodes, words, 0)
    assert data.adjacency[nodes.new].nnz == 0
    assert not np.intersect1d(data.nodes, nodes.new).size
    assert data.split.train_adjacency.shape == (len(data.nodes),) * 2


def test_every_method_has_settings_and_a_scorer_for_its_tasks(cora):
    config = cora[0]
    for task in ("links", "new_nodes", "classification"):
        for method in compared.methods(task):
            assert compared.grid(config, method, task)
            assert compared.scorers(config, method, task)


@pytest.mark.parametrize("task", ["links", "new_nodes", "classification"])
def test_one_method_is_chosen_and_tested_on_each_task(cora, task):
    config, adjacency, words, labels = cora
    settings = {"dim": 80, "penalty": 0.2}
    records = compared.validate(config, adjacency, words, labels, task, "tadw", settings, 0)
    select = {
        "links": select_links,
        "new_nodes": select_new_nodes,
        "classification": select_classification,
    }[task]
    chosen = select([records])["tadw"]
    result = compared.test(config, adjacency, words, labels, task, "tadw", chosen, 100)
    if task == "links":
        assert result["trained"]["uniform"]["auc"] > 0.8
    elif task == "new_nodes":
        assert result["uniform"]["auc"] > 0.7
    else:
        assert result["classification"] > 0.5 and result["nmi"] > 0.2
