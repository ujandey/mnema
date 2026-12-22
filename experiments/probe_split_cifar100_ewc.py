# Copyright (c) 2026 COGNX
# SPDX-License-Identifier: Apache-2.0
# See the LICENSE file at the repository root for the full terms.
"""Training-only EWC stability probe used to select lambda for Split CIFAR-100.

Plain SGD on the EWC quadratic penalty is stable only while lr * lambda * sum_t F_t
stays below 2 for every weight. The Split-MNIST default (lambda = 100) exceeds that
on CIFAR. This probe walks a fixed grid in DESCENDING order and trains EWC on every
seed's full training stream, recording divergence and the worst lr*lambda*sum F after
each Fisher snapshot. A lambda is rejected at its first divergent seed; the first
lambda that stays finite for all seeds is selected and smaller values are not run.
It never reads CIFAR test data.

    python experiments/probe_split_cifar100_ewc.py            # full streams, seeds 0-9
"""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from benchmarks import research_split_cifar100 as cifar
from experiments.research_results import atomic_json
from experiments.run_split_cifar100 import HIDDEN, DATA_DIR
from experiments.split_cifar100_models import FastEWC


def probe(data, ewc_lambda, lr, seed, train_per_task):
    trains, _, _ = cifar.task_indices(data["train_lbl"], data["test_lbl"], seed, train_per_task)
    np.random.seed(seed)
    model = FastEWC(n_in=cifar.N_INPUT, n_hidden=HIDDEN, n_out=cifar.N_CLASSES, lr=lr, ewc_lambda=ewc_lambda)
    gains = []
    for task, order in enumerate(trains):
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                for index in order:
                    model.observe(data["train_img"][index], int(data["train_lbl"][index]))
        except FloatingPointError as error:
            return {"lambda": ewc_lambda, "stable": False, "diverged_in_task": task + 1,
                    "error": str(error), "max_step_gain_after_task": gains}
        if task < len(trains) - 1:
            model.consolidate(data["train_img"], data["train_lbl"], order)
            gains.append(max(float((lr * ewc_lambda * sum(f[k] for f in model.fishers)).max())
                             for k in model.fishers[0]))
            print(f"lambda={ewc_lambda}: after task {task + 1} max lr*lambda*sumF = {gains[-1]:.3f}", flush=True)
    return {"lambda": ewc_lambda, "stable": True, "diverged_in_task": None, "max_step_gain_after_task": gains}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=float, nargs="+", default=[100.0, 10.0, 1.0, 0.1])
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, default=10, help="Seeds 0..N-1 (the benchmark seed set)")
    parser.add_argument("--train-per-task", type=int, default=0, help="0 means the full 5,000 per task")
    parser.add_argument("--output", type=Path, default=ROOT / "results/split_cifar100/ewc_lambda_probe.json")
    args = parser.parse_args(argv)
    data = cifar.load_cifar100(DATA_DIR)
    selected, runs = None, []
    for value in sorted(args.grid, reverse=True):
        for seed in range(args.seeds):
            run = probe(data, value, args.lr, seed, args.train_per_task or None)
            runs.append({"seed": seed, **run})
            if not run["stable"]:
                print(f"lambda={value}: rejected (diverged on seed {seed}, task {run['diverged_in_task']})", flush=True)
                break
        else:
            selected = value
            break
    result = {"purpose": "Select EWC lambda by training stability only; no test data used",
              "criterion": ("largest grid value (searched in descending order) that trains through all "
                            "tasks without non-finite weights on every seed's training stream"),
              "stability_bound": "explicit SGD on the penalty requires lr*lambda*sum_t F_t < 2 per weight",
              "lr": args.lr, "seeds": list(range(args.seeds)), "train_per_task": args.train_per_task or 5000,
              "grid": sorted(args.grid, reverse=True), "runs": runs, "selected_lambda": selected,
              "max_step_gain_selected": None if selected is None else max(
                  max(r["max_step_gain_after_task"]) for r in runs if r["lambda"] == selected)}
    atomic_json(args.output, result)
    print(f"Selected lambda = {result['selected_lambda']}; wrote {args.output}")


if __name__ == "__main__":
    main()
