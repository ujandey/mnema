# Copyright (c) 2026 COGNX
# SPDX-License-Identifier: Apache-2.0
# See the LICENSE file at the repository root for the full terms.
"""Split CIFAR-100 Class-IL: five dense baselines + MNEMA (10 tasks x 10 classes); resumable.

Run ``--mode smoke`` (seed 0, reduced training stream) before ``--mode full``.
Outputs go to results/split_cifar100/<mode>/, separate from Split-MNIST.
"""
import os
# One BLAS thread per process: deterministic and no oversubscription with --workers.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from baselines.research_mlp import normalize
from benchmarks import research_split_cifar100 as cifar
from benchmarks.research_split_mnist import sequence_hash
from experiments.research_memory import memory_report, faststore_memory
from experiments.research_results import atomic_json, digest, seal_result, statistics
from experiments.research_state import state_hash
from experiments.split_cifar100_models import (FastMLP, FastReplayMLP, FastEWC, FastDERPP,
                                               ClassCountCheckpointInference)
from mnema.model import MNEMA

METHODS = {"Naive MLP": "naive", "Replay-300 (Research)": "replay300",
           "Replay-64KiB": "replay64kib", "EWC": "ewc", "DER++-300": "derpp300", "MNEMA": "mnema"}
# Split-MNIST MNEMA settings; only the input width and class count change for CIFAR.
MNEMA_PARAMETERS = {"n_in": cifar.N_INPUT, "n_s": 16384, "k": 64, "d": cifar.N_CLASSES, "budget_bytes": 65536}
REPLAY_BUDGET_BYTES = 65536
HIDDEN = 256
EVAL_BATCH = 1000
OUTPUT_ROOT = ROOT / "results" / "split_cifar100"
DATA_DIR = ROOT / "data" / "cifar-100"


def build_model(method, seed, config):
    np.random.seed(seed)
    random.seed(seed)
    hp = config["hyperparameters"]
    shape = {"n_in": cifar.N_INPUT, "n_hidden": HIDDEN, "n_out": cifar.N_CLASSES, "lr": hp["lr"]}
    if method == "MNEMA":
        return MNEMA(**MNEMA_PARAMETERS)
    if method == "Naive MLP":
        return FastMLP(**shape)
    if method.startswith("Replay"):
        return FastReplayMLP(seed=seed + 10000, capacity=hp["replay_capacity"],
                         budget_bytes=REPLAY_BUDGET_BYTES if method == "Replay-64KiB" else None, **shape)
    if method == "EWC":
        return FastEWC(ewc_lambda=hp["ewc_lambda"], **shape)
    return FastDERPP(seed=seed + 10000, alpha=hp["der_alpha"], beta=hp["der_beta"],
                 capacity=hp["replay_capacity"], **shape)


def metrics(matrix):
    """Class-IL metrics for a lower-triangular T x T matrix (fractions; None above diagonal).

    final_acc = mean_j R[T-1, j]. forgetting = mean_{j<T-1}(max_{t=j..T-2} R[t,j] - R[T-1,j]),
    in percentage points; negative values are kept.
    """
    n = len(matrix)
    assert n >= 2 and all(len(row) == n for row in matrix)
    for t, row in enumerate(matrix):
        assert all(v is None for v in row[t + 1:]), "Unseen tasks must not be evaluated"
        assert all(v is not None and np.isfinite(v) and 0 <= v <= 1 for v in row[:t + 1])
    final = matrix[-1]
    forgetting = [max(matrix[t][j] for t in range(j, n - 1)) - final[j] for j in range(n - 1)]
    return {"final_acc": float(np.mean(final) * 100),
            "forgetting": float(np.mean(forgetting) * 100),
            "forgetting_per_task": [float(f * 100) for f in forgetting],
            "seen_accuracy": [float(np.mean(matrix[t][:t + 1]) * 100) for t in range(n)]}


def evaluate_seen(model, data, tests, task, is_mnema=False):
    """Label-free, task-ID-free inference on every seen task's test set.

    Dense baselines: batched forward. MNEMA: per image from an identical restored
    checkpoint (Split-MNIST semantics), with a reverse-order check at the last task.
    """
    before = state_hash(model)
    row, digests = [], []
    checkpoint = ClassCountCheckpointInference(model, cifar.N_CLASSES) if is_mnema else None
    final = task == len(tests) - 1
    for indices in tests[:task + 1]:
        if is_mnema:
            predictions = np.array([checkpoint.predict(data["test_img"][i]) for i in indices], dtype=np.uint8)
            if final:
                backwards = np.array([checkpoint.predict(data["test_img"][i]) for i in indices[::-1]], dtype=np.uint8)
                assert np.array_equal(predictions, backwards[::-1]), "Test order changed MNEMA predictions"
            row.append(float(np.mean(predictions == data["test_lbl"][indices])))
            digests.append(hashlib.sha256(predictions.tobytes()).hexdigest())
            continue
        predictions = np.concatenate([
            model.forward(normalize(data["test_img"][indices[i:i + EVAL_BATCH]]))[1].argmax(axis=1)
            for i in range(0, len(indices), EVAL_BATCH)]).astype(np.uint8)
        row.append(float(np.mean(predictions == data["test_lbl"][indices])))
        digests.append(hashlib.sha256(predictions.tobytes()).hexdigest())
    after = state_hash(model)
    assert before == after, "Evaluation modified model or RNG state"
    return row + [None] * (len(tests) - task - 1), digests


def _dtype_label(dtype):
    return f"{dtype.base.name}[{','.join(map(str, dtype.shape))}]" if dtype.shape else dtype.name


def replay_budget_check(model):
    """Verify the byte cap against the stored CIFAR rows plus buffer metadata."""
    buffer = model.buffer
    row = buffer.rows.dtype
    total = buffer.rows.nbytes + buffer.counters.nbytes
    check = {"budget_bytes": buffer.budget_bytes, "row_fields": {n: _dtype_label(row.fields[n][0]) for n in row.names},
             "row_itemsize_bytes": row.itemsize, "capacity_rows": len(buffer.rows),
             "row_payload_bytes": buffer.rows.nbytes, "metadata_counters_bytes": buffer.counters.nbytes,
             "total_bytes": total, "headroom_bytes": None if buffer.budget_bytes is None else buffer.budget_bytes - total,
             "one_more_row_fits": None if buffer.budget_bytes is None else total + row.itemsize <= buffer.budget_bytes}
    if buffer.budget_bytes is not None:
        assert total == buffer.memory_bytes <= buffer.budget_bytes and not check["one_more_row_fits"]
    return check


def run_one(data, trains, tests, seed, method, config):
    model = build_model(method, seed, config)
    n_tasks = len(trains)
    matrix, prediction_digests, memory = [], [], []
    fisher_counts, step_gains = [], []
    is_mnema = method == "MNEMA"
    monitor = {"observations": 0, "over_budget_observations": 0, "max_actual_active_payload_bytes": 0,
               "max_implementation_occupancy_bytes": 0, "max_active_rows": 0}
    started = time.perf_counter()
    for task, order in enumerate(trains):
        print(f"  seed {seed} | {method} | task {task + 1}/{n_tasks} | train={len(order)}", flush=True)
        for index in order:
            if is_mnema:
                model.step(normalize(data["train_img"][index]), y=int(data["train_lbl"][index]), is_training=True)
                current = faststore_memory(model.store)
                monitor["observations"] += 1
                monitor["over_budget_observations"] += int(current["actual_exceeds_configured_budget"])
                for key, field in (("max_actual_active_payload_bytes", "actual_active_payload_bytes"),
                                   ("max_implementation_occupancy_bytes", "implementation_occupancy_bytes"),
                                   ("max_active_rows", "active_rows")):
                    monitor[key] = max(monitor[key], current[field])
            else:
                model.observe(data["train_img"][index], int(data["train_lbl"][index]))
        if method == "EWC" and task < n_tasks - 1:
            limit = config["hyperparameters"]["fisher_samples"]
            fisher_indices = order if limit == 0 else order[:limit]
            model.consolidate(data["train_img"], data["train_lbl"], fisher_indices)
            fisher_counts.append(len(fisher_indices))
            lr, lam = config["hyperparameters"]["lr"], config["hyperparameters"]["ewc_lambda"]
            step_gains.append(max(float((lr * lam * sum(f[k] for f in model.fishers)).max()) for k in model.fishers[0]))
        row, digests = evaluate_seen(model, data, tests, task, is_mnema)
        matrix.append(row)
        prediction_digests.append(digests)
        report = memory_report(model, is_mnema)
        report.pop("array_inventory")
        memory.append(report)
    result = {"status": "complete", "mode": config["mode"], "label": config["label"],
              "config_id": config["config_id"], "seed": seed, "method": method,
              "stream_hashes": [sequence_hash(i) for i in trains],
              "test_hashes": [sequence_hash(i) for i in tests],
              "accuracy_matrix": matrix, "prediction_sha256": prediction_digests,
              "metrics": metrics(matrix), "memory_final": memory[-1], "memory_by_task": memory,
              "replay_budget_check": replay_budget_check(model) if hasattr(model, "buffer") else None,
              "training_samples": int(sum(map(len, trains))),
              "evaluation_samples": int(sum(len(i) for t in range(n_tasks) for i in tests[:t + 1])),
              "optimizer_updates": getattr(model, "updates", None), "replay_draws": getattr(model, "replay_draws", None),
              "faststore_monitor": monitor if is_mnema else None,
              "fisher_sample_counts": fisher_counts,
              "ewc_max_step_gain_after_task": step_gains or None, "host": host_info(), "wall_time_s": time.perf_counter() - started}
    del model
    gc.collect()
    return seal_result(result)


def valid_result(result, config, seed, method, stream_hashes):
    try:
        payload = {k: v for k, v in result.items() if k != "result_digest"}
        return (result["result_digest"] == digest(payload) and result["status"] == "complete"
                and result["config_id"] == config["config_id"] and result["seed"] == seed
                and result["method"] == method and result["stream_hashes"] == stream_hashes
                and result["metrics"] == metrics(result["accuracy_matrix"]))
    except (KeyError, TypeError, ValueError, AssertionError):
        return False


def source_manifest():
    paths = sorted((ROOT / "mnema").glob("*.py"))
    paths += [ROOT / p for p in ("baselines/mlp.py", "baselines/research_mlp.py", "baselines/research_replay.py",
                                "baselines/ewc.py", "baselines/derpp.py", "benchmarks/research_split_cifar100.py",
                                "benchmarks/research_split_mnist.py", "experiments/research_memory.py",
                                "experiments/research_results.py", "experiments/research_state.py",
                                "experiments/run_split_cifar100.py", "experiments/split_cifar100_models.py")]
    # Normalise line endings so Windows (CRLF) and Linux checkouts hash identically.
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--seeds", type=int, default=None, help="Seeds 0..N-1 (default: smoke 1, full 10)")
    parser.add_argument("--smoke-train", type=int, default=1000, help="Training images per task in smoke mode")
    parser.add_argument("--workers", type=int, default=1, help="Parallel seed-method processes (results are identical)")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--ewc-lambda", type=float, default=1.0,
                        help="Default from the training-only stability probe (MNIST default 100 diverges)")
    parser.add_argument("--fisher-samples", type=int, default=0, help="Per-task samples; 0 means all")
    parser.add_argument("--der-alpha", type=float, default=0.5)
    parser.add_argument("--der-beta", type=float, default=0.5)
    parser.add_argument("--only-seed", type=int, default=None, help="Shard: run only this seed (no report)")
    parser.add_argument("--only-method", choices=tuple(METHODS.values()), default=None,
                        help="Shard: run only this method slug (no report)")
    parser.add_argument("--output", type=Path, default=None, help="Override results/split_cifar100/<mode>")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    args.seeds = args.seeds if args.seeds is not None else (1 if args.mode == "smoke" else 10)
    if args.seeds < 1 or args.workers < 1 or args.fisher_samples < 0:
        parser.error("Seeds and workers must be positive; Fisher samples nonnegative")
    if not (np.isfinite(args.lr) and args.lr > 0):
        parser.error("Learning rate must be positive and finite")
    if any(not np.isfinite(v) or v < 0 for v in (args.ewc_lambda, args.der_alpha, args.der_beta)):
        parser.error("Coefficients must be finite and nonnegative")
    if args.only_seed is not None and not 0 <= args.only_seed < args.seeds:
        parser.error("--only-seed must be in the configured seed range")
    if args.mode == "smoke" and not 1 <= args.smoke_train <= 5000:
        parser.error("--smoke-train must be in 1..5000")
    return args


def host_info():
    return {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count()}


def build_config(args, data):
    train_per_task = args.smoke_train if args.mode == "smoke" else None
    _, _, sizes = cifar.task_indices(data["train_lbl"], data["test_lbl"], 0, train_per_task)
    params = cifar.N_INPUT * HIDDEN + HIDDEN + HIDDEN * cifar.N_CLASSES + cifar.N_CLASSES
    config = {
        "schema_version": 1, "benchmark": "Split CIFAR-100 Class-IL", "mode": args.mode,
        "label": "SMOKE TEST (one seed, reduced training stream)" if args.mode == "smoke"
                 else "FULL DATA / RESEARCH PROTOCOL",
        "dataset": {"name": "CIFAR-100 (python version)", "url": cifar.URL, "archive_md5": cifar.EXPECTED_MD5,
                    "archive_sha256": data["hashes"], "split": "official 50,000 train / 10,000 test; no validation split",
                    "labels": "100 fine labels used directly as output units"},
        "class_order": {"definition": f"numpy.random.RandomState({cifar.CLASS_ORDER_SEED}).permutation(100)",
                        "order": cifar.CLASS_ORDER, "tasks": cifar.task_classes(),
                        "task_class_names": [[data["class_names"][c] for c in t] for t in cifar.task_classes()],
                        "shared_across_methods_and_seeds": True},
        "task_sizes": sizes, "train_per_task": train_per_task,
        "seeds": list(range(args.seeds)), "methods": list(METHODS),
        "input_representation": {"stored": "uint8 RGB, 3072 values per image in CIFAR order (1024 R, 1024 G, 1024 B; row-major 32x32)",
                                 "model_input": "float32 x/255 in [0,1], flattened 3072-vector; no mean/std normalization, no augmentation",
                                 "replay_storage": "raw uint8 3072-byte image + uint8 label (+100 float32 stored logits for DER++)"},
        "backbone": {"type": "ResearchMLP family (Split-MNIST baseline classes via bitwise-identical allocation-free subclasses)", "dimensions": [cifar.N_INPUT, HIDDEN, cifar.N_CLASSES],
                     "activation": "ReLU", "head": "single shared 100-way softmax head, no task masking", "dtype": "float32",
                     "init": "He normal from np.random.seed(seed)", "parameters": params, "parameter_bytes": params * 4},
        "training_budget": {"epochs": 1, "batch_size": 1, "optimizer": "plain SGD, constant lr",
                            "updates_per_method": sum(s["train"] for s in sizes),
                            "replay_batch_size": 1, "note": "Single online pass, identical to the Split-MNIST protocol"},
        "mnema_parameters": MNEMA_PARAMETERS,
        "mnema_note": ("Split-MNIST MNEMA settings unchanged except n_in=3072 and d=100. The configured 64 KiB "
                       "FastStore budget counts 2*d+5 = 205 bytes per row (actual 208), i.e. at most 319 active rows "
                       "for 100 classes; MNEMA's other state (cortex, eligibility, separator) is reported separately."),
        "hyperparameters": {"lr": args.lr, "replay_capacity": 300, "replay_budget_bytes": REPLAY_BUDGET_BYTES,
                            "replay_policy": "reservoir; sample before insertion; mean current+replay CE",
                            "ewc_lambda": args.ewc_lambda, "fisher_samples": args.fisher_samples,
                            "fisher_type": "per-example empirical diagonal; task-wise snapshots; skip last task",
                            "der_alpha": args.der_alpha, "der_beta": args.der_beta,
                            "der_loss": "CE(current)+alpha*mean(logit_error^2 over 100 logits)+beta*CE(independent replay)",
                            "selection": ("Split-MNIST defaults reused except EWC lambda: 100 and 10 diverge on CIFAR "
                                          "training streams (lr*lambda*F > 2), so lambda is the largest value in "
                                          "{100,10,1,0.1} stable on all seeds' full training streams "
                                          "(experiments/probe_split_cifar100_ewc.py; training data only). "
                                          "Nothing tuned on CIFAR test data")},
        "protocol": {"class_il": True, "task_id_at_inference": False, "n_tasks": cifar.N_TASKS,
                     "evaluation": "after each task, all test images of every seen task (1,000 per task); unseen tasks are not evaluated",
                     "inference": (f"dense baselines: batched forward ({EVAL_BATCH} images), argmax over all 100 logits. "
                                   "MNEMA: one image at a time from an identical restored checkpoint (incl. RNG), "
                                   "reverse-order check at the final checkpoint. State hash checked unchanged"),
                     "final_acc": "mean_j R[9,j] (equals accuracy over all 10,000 test images)",
                     "forgetting": "mean_{j=0..8}(max_{t=j..8} R[t,j] - R[9,j]) in pp; negative allowed",
                     "aggregation": "mean and sample SD (ddof=1) across seeds",
                     "seed_stream": "default_rng(SeedSequence([seed,101])) per-task permutations; independent of model RNG",
                     "model_seed": "np.random.seed(seed) for weights; buffer RNG default_rng(seed+10000)",
                     "smoke_selection": "first N of each shuffled training stream; full test sets",
                     "memory": "unique resident NumPy array payload; excludes Python objects, PRNG internals, dataset and scratch"},
        "source_sha256": source_manifest(),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "blas_threads": 1},
    }
    config["config_id"] = digest(config)
    # Host details are recorded but excluded from the ID so CI shards on different runner
    # kernels can be merged; each raw result also records its own host.
    config["host"] = host_info()
    config["created_utc"] = datetime.now(timezone.utc).isoformat()
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        config["git_commit"] = git.stdout.strip() if git.returncode == 0 else None
    except FileNotFoundError:
        config["git_commit"] = None
    return config


_WORKER = {}


def _init_worker(data_dir):
    _WORKER["data"] = cifar.load_cifar100(data_dir)


def _run_pair(seed, method, config, train_per_task):
    data = _WORKER["data"]
    trains, tests, _ = cifar.task_indices(data["train_lbl"], data["test_lbl"], seed, train_per_task)
    return run_one(data, trains, tests, seed, method, config)


def aggregate(config, results):
    summary = {}
    for method in config["methods"]:
        runs = sorted((r for r in results if r["method"] == method), key=lambda r: r["seed"])
        if not runs:
            continue
        matrices = np.array([[[np.nan if v is None else v for v in row] for row in r["accuracy_matrix"]] for r in runs])
        curves = np.array([r["metrics"]["seen_accuracy"] for r in runs])
        summary[method] = {
            "seeds": [r["seed"] for r in runs],
            "final_acc": statistics([r["metrics"]["final_acc"] for r in runs]),
            "forgetting": statistics([r["metrics"]["forgetting"] for r in runs]),
            "seen_accuracy_mean": curves.mean(axis=0).tolist(),
            "seen_accuracy_std": curves.std(axis=0, ddof=1).tolist() if len(runs) > 1 else None,
            "accuracy_matrix_mean": [[None if np.isnan(v) else float(v) for v in row] for row in matrices.mean(axis=0)],
            "resident_array_bytes": runs[0]["memory_final"]["total_resident_array_bytes"],
            "replay_buffer_bytes": runs[0]["memory_final"].get("buffer_bytes"),
            "replay_capacity": runs[0]["memory_final"].get("replay_capacity"),
            "wall_time_s": statistics([r["wall_time_s"] for r in runs]),
            "faststore": None if method != "MNEMA" else {
                "peak_active_rows": max(r["faststore_monitor"]["max_active_rows"] for r in runs),
                "peak_actual_payload_bytes": max(r["faststore_monitor"]["max_actual_active_payload_bytes"] for r in runs),
                "over_budget_observations": sum(r["faststore_monitor"]["over_budget_observations"] for r in runs)},
        }
    expected = len(config["seeds"]) * len(config["methods"])
    return {"mode": config["mode"], "label": config["label"], "config_id": config["config_id"],
            "complete": len(results) == expected, "completed_runs": len(results), "expected_runs": expected,
            "methods": summary}


def main(argv=None):
    args = parse_args(argv)
    data = cifar.load_cifar100(args.data_dir)
    config = build_config(args, data)
    output = args.output or OUTPUT_ROOT / args.mode
    config_path = output / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous["config_id"] != config["config_id"]:
            raise ValueError(f"{config_path} has a different configuration/source/environment; "
                             "move it aside or use --output for a new run")
        config = previous
    atomic_json(config_path, config)
    atomic_json(output / "class_order.json", config["class_order"])
    atomic_json(output / "status.json", {"status": "running", "config_id": config["config_id"]})
    train_per_task = config["train_per_task"]
    results, pending = {}, []
    for seed in config["seeds"]:
        trains, _, _ = cifar.task_indices(data["train_lbl"], data["test_lbl"], seed, train_per_task)
        hashes = [sequence_hash(i) for i in trains]
        if args.only_seed is not None and seed != args.only_seed:
            continue
        for method, slug in METHODS.items():
            if args.only_method is not None and slug != args.only_method:
                continue
            path = output / "raw" / f"seed_{seed}_{slug}.json"
            if path.exists():
                try:
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    if valid_result(cached, config, seed, method, hashes):
                        results[(seed, method)] = cached
                        print(f"Resume: verified and skipped seed {seed} | {method}", flush=True)
                        continue
                except (ValueError, OSError):
                    pass
            pending.append((seed, method, path))

    def store(seed, method, path, result):
        atomic_json(path, result)
        results[(seed, method)] = result
        m = result["metrics"]
        print(f"Done seed {seed} | {method}: final ACC {m['final_acc']:.2f}% | forgetting {m['forgetting']:.2f} pp "
              f"| {result['wall_time_s']:.0f}s", flush=True)

    if args.workers == 1:
        _WORKER["data"] = data
        for seed, method, path in pending:
            store(seed, method, path, _run_pair(seed, method, config, train_per_task))
    elif pending:
        del data
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.data_dir,)) as pool:
            futures = {pool.submit(_run_pair, seed, method, config, train_per_task): (seed, method, path)
                       for seed, method, path in pending}
            for future in as_completed(futures):
                store(*futures[future], future.result())
    if args.only_seed is not None or args.only_method is not None:
        atomic_json(output / "status.json", {"status": "shard complete", "config_id": config["config_id"],
                                             "runs": sorted(f"{s}:{m}" for s, m in results)})
        print(f"Shard finished ({len(results)} runs). Outputs: {output}", flush=True)
        return
    ordered = [results[(s, m)] for s in config["seeds"] for m in config["methods"]]
    summary = aggregate(config, ordered)
    atomic_json(output / "summaries" / "summary.json", summary)
    from experiments.report_split_cifar100 import write_report
    write_report(output, config, ordered, summary)
    atomic_json(output / "status.json", {"status": "complete", "mode": config["mode"],
                                         "completed_runs": len(ordered), "config_id": config["config_id"]})
    print(f"{config['label']}: finished. Outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
