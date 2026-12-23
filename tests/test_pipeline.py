import json
from concurrent.futures import Future

import pytest

from graphcca.config import Config
from graphcca.pipeline import run
from graphcca.report import summarise
from graphcca.tuning import select_links, tune


class Inline:
    """A stand-in for a process pool that runs each job at once."""

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future


@pytest.mark.parametrize("values", [{"typo": 1}, {"search": {"typo": [1]}}])
def test_config_rejects_unknown_keys(tmp_path, values):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"dataset": "cora"} | values))
    with pytest.raises(ValueError, match="typo"):
        Config.load(path)


def test_selection_keeps_trained_scorers_out_of_the_unsupervised_column():
    cosine, metric = {"kind": "cosine"}, {"kind": "metric"}
    records = [
        {"method": "m", "settings": {}, "scorer": s, "val": {"uniform": v, "two_hop": v}}
        for s, v in ((cosine, 0.6), (metric, 0.9))
    ]
    chosen = select_links([records])["m"]
    assert chosen["unsupervised"]["uniform"]["scorer"] == cosine
    assert chosen["trained"]["uniform"]["scorer"] == metric


@pytest.mark.filterwarnings("ignore:CCA did not converge")
def test_short_tune_and_run_on_real_cora_cover_all_three_tasks():
    search = {
        "text_dim": [8],
        "text_noise": [0.5],
        "node_dim": [8],
        "skip_gram": [False],
        "latent_dim": [4],
        "text_weight": [1.0],
        "link_weight": [0.5],
        "concat_weight": [1.0],
        "new_text_weight": [1.0],
        "ridge_alpha": [1.0],
        "gae_size": [[8, 4]],
        "metric_rate": [0.003],
        "hard_fraction": [0.0],
    }
    config = Config(
        dataset="cora",
        walks_per_node=1,
        walk_length=5,
        word2vec_epochs=1,
        autoencoder_epochs=1,
        predictor_epochs=2,
        cca_max_iterations=3,
        cca_warmup=1,
        tune_seeds=1,
    )
    config = config.with_values({"search": config.search | search})
    tuned = json.loads(json.dumps(tune(config, Inline(), report=lambda line: None)))
    result = run(config, tuned, seed=100)

    links = result["links"]
    assert {"graphcca", "graphcca + views", "concat"} <= set(links["trained"])
    assert "adamic_adar" in links["unsupervised"]
    assert {"graphcca shared", "graphcca shared + views"} <= set(links["trained"])
    assert {"graphcca + text", "graphcca shared + text"} <= set(result["new_nodes"])
    assert {"graphcca", "graphcca shared"} <= set(result["classification"])
    report = summarise([result])
    for title in ("unsupervised", "trained", "new papers", "Node classification", "dimensions"):
        assert title in report
