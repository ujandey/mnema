# Copyright (c) 2026 COGNX
# SPDX-License-Identifier: Apache-2.0
# See the LICENSE file at the repository root for the full terms.
"""Render saved Split CIFAR-100 results (no training). Kept outside the runner's
source manifest so presentation changes do not invalidate sealed runs.

    python experiments/report_split_cifar100.py results/split_cifar100/full
"""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.research_results import atomic_json


def _fmt(stat):
    return f"{stat['mean']:.2f}" + (f" +/- {stat['std']:.2f}" if stat["std"] is not None else " (n=1)")


def _sd(stat):
    return "" if stat["std"] is None else f"{stat['std']:.4f}"


def write_report(output, config, results, summary):
    """Write per-seed matrices, summary CSV/Markdown and REPORT.md from saved results."""
    output = Path(output)
    methods = config["methods"]
    matrices = {f"seed_{s}": {} for s in config["seeds"]}
    for r in sorted(results, key=lambda r: (r["seed"], methods.index(r["method"]))):
        matrices[f"seed_{r['seed']}"][r["method"]] = r["accuracy_matrix"]
    atomic_json(output / "accuracy_matrices.json",
                {"config_id": config["config_id"],
                 "units": "fraction correct; row t = after training task t, column j = test set of task j; null = not yet seen",
                 "class_order": config["class_order"]["order"], "matrices": matrices})
    (output / "summaries").mkdir(parents=True, exist_ok=True)
    with (output / "summaries" / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "n_seeds", "final_acc_mean", "final_acc_sd", "forgetting_pp_mean",
                         "forgetting_pp_sd", "resident_array_bytes", "replay_buffer_bytes", "replay_capacity"])
        for method, e in summary["methods"].items():
            writer.writerow([method, e["final_acc"]["n"], f"{e['final_acc']['mean']:.4f}", _sd(e["final_acc"]),
                             f"{e['forgetting']['mean']:.4f}", _sd(e["forgetting"]), e["resident_array_bytes"],
                             e["replay_buffer_bytes"] or "", e["replay_capacity"] or ""])
    with (output / "summaries" / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "method", "final_acc", "forgetting_pp", "wall_time_s"])
        for r in sorted(results, key=lambda r: (r["seed"], methods.index(r["method"]))):
            writer.writerow([r["seed"], r["method"], f"{r['metrics']['final_acc']:.4f}",
                             f"{r['metrics']['forgetting']:.4f}", f"{r['wall_time_s']:.1f}"])
    rows = ["| Method | Final ACC (%) | Forgetting (pp) | Resident arrays (bytes) | Replay buffer |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for method, e in summary["methods"].items():
        if e.get("faststore"):
            buffer = (f"FastStore <= {e['faststore']['peak_active_rows']} rows / "
                      f"{e['faststore']['peak_actual_payload_bytes']:,} B peak")
        else:
            buffer = f"{e['replay_capacity']} rows / {e['replay_buffer_bytes']:,} B" if e["replay_capacity"] else "-"
        rows.append(f"| {method} | {_fmt(e['final_acc'])} | {_fmt(e['forgetting'])} | "
                    f"{e['resident_array_bytes']:,} | {buffer} |")
    table = "\n".join(rows)
    (output / "summaries" / "summary_table.md").write_text(table + "\n", encoding="utf-8")

    by_seed = {(r["seed"], r["method"]): r["metrics"] for r in results}
    seed_header = "| Seed | " + " | ".join(methods) + " |\n| ---: | " + " | ".join("---:" for _ in methods) + " |"
    seed_rows = "\n".join(f"| {s} | " + " | ".join(
        f"{by_seed[(s, m)]['final_acc']:.2f} / {by_seed[(s, m)]['forgetting']:.2f}" if (s, m) in by_seed else "-"
        for m in methods) + " |" for s in config["seeds"])
    n_tasks = config["protocol"]["n_tasks"]
    curves = "\n".join(f"| {m} | " + " | ".join(f"{v:.1f}" for v in e["seen_accuracy_mean"]) + " |"
                       for m, e in summary["methods"].items())
    budget = next((r["replay_budget_check"] for r in results if r["method"] == "Replay-64KiB"), None)
    budget_text = "" if budget is None else (
        "\n## 64 KiB replay cap\n\n"
        f"Each stored row is " + " + ".join(f"`{n}: {t}`" for n, t in budget["row_fields"].items())
        + f" = {budget['row_itemsize_bytes']:,} bytes. Buffer metadata are two int64 counters "
        f"({budget['metadata_counters_bytes']} bytes). Capacity = floor(({budget['budget_bytes']:,} - "
        f"{budget['metadata_counters_bytes']}) / {budget['row_itemsize_bytes']:,}) = **{budget['capacity_rows']} rows**; "
        f"{budget['row_payload_bytes']:,} + {budget['metadata_counters_bytes']} = **{budget['total_bytes']:,} B <= "
        f"{budget['budget_bytes']:,} B** (headroom {budget['headroom_bytes']:,} B; a further row would exceed the cap). "
        "The cap is asserted after every insertion; PRNG internals and Python object headers are excluded, "
        "as in Split-MNIST.\n")
    ewc = [r["ewc_max_step_gain_after_task"] for r in results if r["method"] == "EWC" and r.get("ewc_max_step_gain_after_task")]
    ewc_text = "" if not ewc else (
        f"\nEWC stability margin: the largest lr*lambda*sum F over all weights, snapshots and seeds is "
        f"{max(max(g) for g in ewc):.3f} (explicit SGD requires < 2).\n")
    mnema_text = "" if "mnema_parameters" not in config else (
        f"\nMNEMA uses its Split-MNIST settings with n_in={config['mnema_parameters']['n_in']} and "
        f"d={config['mnema_parameters']['d']}. {config['mnema_note']} MNEMA is evaluated one image at a time from "
        "an identical restored checkpoint; the dense baselines use batched inference.\n")
    hp, sizes, budget_cfg = config["hyperparameters"], config["task_sizes"], config["training_budget"]
    mode_flag = f"--mode {config['mode']}" + (f" --smoke-train {config['train_per_task']}"
                                              if config["mode"] == "smoke" and config["train_per_task"] != 1000 else "")
    seeds_flag = "" if len(config["seeds"]) == (1 if config["mode"] == "smoke" else 10) else f" --seeds {len(config['seeds'])}"
    plot_names = [("final_accuracy", "Final accuracy"), ("forgetting", "Forgetting"),
                  ("continual_learning_progress", "Continual-learning progress"),
                  ("retention_matrices", "Retention matrices"), ("accuracy_vs_memory", "Accuracy vs memory"),
                  ("forgetting_vs_memory", "Forgetting vs memory")]
    present = [(f, t) for f, t in plot_names if (output / "plots" / f"{f}.png").exists()]
    plots_text = "" if not present else "\n## Figures\n\n" + "\n".join(
        f"![{t}](plots/{f}.png)" for f, t in present) + (
        "\n\nPNG and PDF in `plots/`; regenerate with `python experiments/plot_split_cifar100.py <bundle>`.\n")
    seed_text = (f"seed {config['seeds'][0]}" if len(config["seeds"]) == 1
                 else f"seeds {config['seeds'][0]}-{config['seeds'][-1]}")
    report = f"""# Split CIFAR-100 baseline report: {config['label']}

Config `{config['config_id'][:16]}` · {summary['completed_runs']}/{summary['expected_runs']} seed-method runs · {seed_text} · created {config['created_utc'][:19]} UTC · commit `{config.get('git_commit')}`

Class-incremental learning: {n_tasks} tasks x 10 classes, one shared 100-way head, no task IDs at inference.
After each task, the full test set of every seen task is evaluated. Values are the mean +/- sample SD (ddof=1) across seeds.

{table}

Final ACC = mean accuracy over all ten tasks after the last task. Forgetting = mean over tasks 1-9 of
(best earlier accuracy - final accuracy), in percentage points. No significance test is claimed.
{ewc_text}{mnema_text}
{plots_text}
## Seen-class accuracy after each task (mean %)

| Method | {' | '.join(f'T{t + 1}' for t in range(n_tasks))} |
| --- | {' | '.join('---:' for _ in range(n_tasks))} |
{curves}

## Per seed (final ACC % / forgetting pp)

{seed_header}
{seed_rows}

## Setup

- **Data:** official CIFAR-100 split (MD5 `{config['dataset']['archive_md5']}`); {sizes[0]['train']:,} of {sizes[0]['full_train']:,} training images per task, all {sizes[0]['test']:,} test images per task; no validation split.
- **Class order:** `{config['class_order']['definition']}`, identical for every method and seed. Full mapping with names in `class_order.json`.
- **Training order:** per-seed permutation of each task's training images, `default_rng(SeedSequence([seed, 101]))`; shared by all methods.
- **Input:** raw 32x32x3 uint8 -> float32 /255, flattened to 3,072; no normalization or augmentation. Replay buffers store the raw uint8 image.
- **Backbone:** MLP 3072-256-100, ReLU, float32, {config['backbone']['parameters']:,} parameters, single 100-way head.
- **Training budget:** {budget_cfg['epochs']} pass, batch size {budget_cfg['batch_size']}, plain SGD lr={hp['lr']}; replay batch 1; {budget_cfg['updates_per_method']:,} updates per method.
- **Hyperparameters:** EWC lambda={hp['ewc_lambda']:g} (Fisher from {hp['fisher_samples'] or 'all'} samples per task); DER++ alpha={hp['der_alpha']:g}, beta={hp['der_beta']:g}; replay capacity {hp['replay_capacity']}. {hp['selection']}.
{budget_text}
## Reproduce

```bash
python -m pip install -r experiments/research_requirements.txt   # Python 3.11.7
python experiments/run_split_cifar100.py {mode_flag}{seeds_flag} --workers 2
python experiments/report_split_cifar100.py {output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else output}
```

See [docs/SPLIT_CIFAR100.md](../../../docs/SPLIT_CIFAR100.md) for the full protocol.

## Files

- `config.json`: configuration, dataset hash, source SHA-256, software, commit
- `class_order.json`: class-to-task mapping with class names
- `accuracy_matrices.json`: per-seed, per-method 10x10 accuracy matrices (lower triangular)
- `raw/seed_<s>_<method>.json`: sealed per-run records with memory, prediction digests, replay budget check
- `summaries/summary.json`, `summary.csv`, `per_seed.csv`, `summary_table.md`
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    directory = args.directory.resolve()
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summaries" / "summary.json").read_text(encoding="utf-8"))
    slugs = {"Naive MLP": "naive", "Replay-300 (Research)": "replay300", "Replay-64KiB": "replay64kib",
             "EWC": "ewc", "DER++-300": "derpp300", "MNEMA": "mnema"}
    results = [json.loads(p.read_text(encoding="utf-8"))
               for s in config["seeds"] for m in config["methods"]
               if (p := directory / "raw" / f"seed_{s}_{slugs[m]}.json").exists()]
    write_report(directory, config, results, summary)
    print(f"Wrote report for {len(results)} runs to {directory}")


if __name__ == "__main__":
    main()
