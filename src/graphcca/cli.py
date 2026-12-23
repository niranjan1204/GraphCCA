"""Command line.

python -m graphcca tune --config configs/cora.json   # choose settings on validation data
python -m graphcca run  --config configs/cora.json   # score the chosen settings on test data
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from graphcca.config import Config
from graphcca.pipeline import TASKS, run
from graphcca.report import summarise
from graphcca.tuning import tune

# Seeds below this are for tuning; test runs start here so their splits are never tuned on.
# Splits 100 to 109 shaped earlier changes to the method, so they are no longer used.
FIRST_TEST_SEED = 300


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="graphcca", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=("tune", "run"))
    parser.add_argument("--config", required=True, help="JSON experiment config")
    parser.add_argument("--jobs", type=int, default=1, help="processes")
    parser.add_argument("--tuned", default="configs/tuned", help="directory of chosen settings")
    parser.add_argument("--seeds", type=int, default=10, help="number of test splits (run)")
    parser.add_argument("--out", default="results", help="output directory (run)")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args(argv)

    config = Config.load(args.config)
    # One thread per process keeps runs repeatable and lets them run side by side.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    chosen = Path(args.tuned) / f"{config.dataset}.json"
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        if args.command == "tune":
            tuned = tune(config, pool, report=lambda line: print(line, flush=True))
            chosen.parent.mkdir(parents=True, exist_ok=True)
            chosen.write_text(json.dumps(tuned, indent=1) + "\n")
            return
        tuned = json.loads(chosen.read_text())
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        seeds = range(FIRST_TEST_SEED, FIRST_TEST_SEED + args.seeds)
        pending = [pool.submit(run, config, tuned, seed, tuple(args.tasks)) for seed in seeds]
        runs = []
        for done in as_completed(pending):
            runs.append(done.result())
            runs.sort(key=lambda result: result["seed"])
            # Written after every seed, so an interrupted experiment keeps what has finished.
            (out / f"{config.dataset}.json").write_text(json.dumps(runs, indent=2) + "\n")
            print(f"finished seed {done.result()['seed']}", flush=True)

    table = summarise(runs)
    (out / f"{config.dataset}.md").write_text(table)
    print(table)
