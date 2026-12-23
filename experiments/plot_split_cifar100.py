# Copyright (c) 2026 COGNX
# SPDX-License-Identifier: Apache-2.0
# See the LICENSE file at the repository root for the full terms.
"""Figures for a saved Split CIFAR-100 bundle (no training).

The same six figure families as the Split-MNIST benchmark, built only from
summaries/summary.json and raw/*.json:

    python experiments/plot_split_cifar100.py results/split_cifar100/full

Colors: validated categorical slots 1-5 in fixed order, one per method and the
same in every figure. Four slots sit below 3:1 contrast on white, so every
colored mark is also named (axis tick, value label or legend). Scatter plots
exceed the 3-color all-pairs cap, so their markers are neutral and identified
by direct labels. Retention matrices use a single-hue (blue) sequential ramp.
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

SLUGS = {"Naive MLP": "naive", "Replay-300 (Research)": "replay300", "Replay-64KiB": "replay64kib",
         "EWC": "ewc", "DER++-300": "derpp300", "MNEMA": "mnema"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # validated light slots 1-6
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlecolor": INK,
        "legend.frameon": False, "savefig.dpi": 220, "savefig.facecolor": "white"})


def generate_plots(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summaries/summary.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not summary["complete"]:
        raise ValueError("Refusing to plot an incomplete comparison")
    results = summary["methods"]
    methods = list(results)
    color = {m: SERIES[i] for i, m in enumerate(methods)}
    n = results[methods[0]]["final_acc"]["n"]
    n_tasks = config["protocol"]["n_tasks"]
    smoke = config["mode"] == "smoke"
    banner = ("SMOKE TEST - one seed, reduced training stream" if smoke
              else "Split CIFAR-100 Class-IL, 10 tasks x 10 classes, full data")
    errors = f"n={n} seeds; error bars: sample SD" if n > 1 else "n=1; seed SD undefined; no error bars"
    labels = [m.replace(" (Research)", "\n(Research)") for m in methods]
    # Auxiliary memory per method from raw records (buffers incl. counters; EWC Fisher + snapshots).
    aux = {}
    for m in methods:
        values = [json.loads((directory / "raw" / f"seed_{s}_{SLUGS[m]}.json").read_text(encoding="utf-8"))
                  ["memory_final"]["auxiliary_content_bytes"] for s in results[m]["seeds"]]
        aux[m] = float(np.mean(values))
    folder = directory / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    _style()

    def save(fig, filename):
        fig.text(0.5, 0.012, f"{banner} | {errors}", ha="center", fontsize=8.5, color=INK_2)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(folder / filename)
        fig.savefig(folder / filename.replace(".png", ".pdf"))
        plt.close(fig)

    # 1-2. Bars: final accuracy and forgetting, value labels (relief rule), thin bars with gaps.
    for metric, title, ylabel, filename in (
            ("final_acc", "Final average accuracy after task 10", "Accuracy (%)", "final_accuracy.png"),
            ("forgetting", "Average forgetting (lower is better)", "Forgetting (percentage points)", "forgetting.png")):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        means = np.array([results[m][metric]["mean"] for m in methods])
        stds = np.array([results[m][metric]["std"] or 0 for m in methods])
        x = np.arange(len(methods))
        ax.bar(x, means, width=0.56, color=[color[m] for m in methods], edgecolor="white", linewidth=2, zorder=2)
        if n > 1:
            ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=INK_2, elinewidth=1, capsize=3, zorder=3)
        top = (means + stds).max()
        for xi, mean, sd in zip(x, means, stds):
            ax.text(xi, mean + sd + top * 0.02, f"{mean:.2f}", ha="center", va="bottom", fontsize=9.5, color=INK)
        if metric == "final_acc":
            ax.axhline(1.0, color=INK_2, linewidth=0.9, zorder=1)
            ax.text(-0.92, 1.0, "chance 1%", va="bottom", ha="left", fontsize=8.5, color=INK_2)
        ax.set_xlim(-0.95, len(methods) - 0.5)
        ax.set_xticks(x, labels)
        ax.set(title=title, ylabel=ylabel, ylim=(0, top * 1.15))
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        save(fig, filename)

    # 3-4. Trade-offs vs auxiliary memory: neutral markers, direct name labels.
    for metric, ylabel, title, filename in (
            ("final_acc", "Final accuracy (%)", "Accuracy-memory trade-off", "accuracy_vs_memory.png"),
            ("forgetting", "Forgetting (percentage points)", "Forgetting-memory trade-off", "forgetting_vs_memory.png")):
        fig, ax = plt.subplots(figsize=(9, 5.4))
        points = []
        for m in methods:
            stat = results[m][metric]
            xk = aux[m] / 1024
            ax.errorbar(xk, stat["mean"], yerr=stat["std"] if n > 1 else None, fmt="o", ms=8, mfc=INK_2,
                        mec="white", mew=2, ecolor=INK_2, elinewidth=1, capsize=3, zorder=3)
            points.append((m, xk, stat["mean"]))
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.3, max(p[1] for p in points) * 4)
        ax.margins(y=0.25)
        ax.set(xlabel="Final auxiliary continual-learning payload (KiB, symlog; Naive = 0)", ylabel=ylabel, title=title)
        ax.text(0.01, 0.02, "Replay/DER++: allocated buffer + counters. EWC: Fisher diagonals + parameter snapshots.\n"
                "MNEMA: active FastStore payload (cortex/separator state reported separately). Dense methods also\n"
                "hold the same 3,249,552-byte MLP. Not exact memory matching.",
                transform=ax.transAxes, fontsize=8, color=INK_2)
        fig.canvas.draw()
        boxes = []
        for m, xk, y in points:
            for dx, dy in ((10, 8), (10, -16), (-10, 8), (-10, -16), (10, 26), (-10, 26), (10, -34), (-10, -34)):
                note = ax.annotate(m, (xk, y), xytext=(dx, dy), textcoords="offset points", fontsize=9.5,
                                   color=INK, ha="left" if dx > 0 else "right")
                box = note.get_window_extent(fig.canvas.get_renderer()).expanded(1.04, 1.25)
                if not any(box.overlaps(b) for b in boxes):
                    boxes.append(box)
                    break
                note.remove()
            else:
                ax.annotate(m, (xk, y), xytext=(10, 48), textcoords="offset points", fontsize=9.5, color=INK)
        save(fig, filename)

    # 5. Retention matrices: small multiples, one shared single-hue scale, unseen cells blank.
    matrices = {m: np.array([[np.nan if v is None else v * 100 for v in row]
                             for row in results[m]["accuracy_matrix_mean"]]) for m in methods}
    vmax = float(np.ceil(np.nanmax([np.nanmax(a) for a in matrices.values()]) / 10) * 10)
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    cmap.set_bad("white")
    cols = 3
    rows = int(np.ceil(len(methods) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.4 * rows + 0.8), squeeze=False, layout="constrained")
    for ax in axes.flat[len(methods):]:
        ax.set_visible(False)
    for ax, m in zip(axes.flat, methods):
        image = ax.imshow(matrices[m], vmin=0, vmax=vmax, cmap=cmap)
        ax.set_title(m)
        ax.set_xticks(range(n_tasks), [str(t + 1) for t in range(n_tasks)], fontsize=8)
        ax.set_yticks(range(n_tasks), [str(t + 1) for t in range(n_tasks)], fontsize=8)
        ax.set(xlabel="Evaluated task", ylabel="After learning task")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02)
    bar.set_label("Mean accuracy on task test set (%)", color=INK_2)
    bar.outline.set_visible(False)
    fig.suptitle("Retention matrices - mean accuracy (%); blank = task not yet seen", fontsize=13,
                 fontweight="semibold", color=INK)
    fig.supxlabel(f"{banner} | cells: mean over {n} seed(s); per-seed values in accuracy_matrices.json",
                  fontsize=8.5, color=INK_2)
    fig.savefig(folder / "retention_matrices.png")
    fig.savefig(folder / "retention_matrices.pdf")
    plt.close(fig)

    # 6. Continual-learning progress: 2px lines, >=8px markers, SD bands, legend.
    fig, ax = plt.subplots(figsize=(9, 5.4))
    steps = np.arange(1, n_tasks + 1)
    for m in methods:
        mean = np.array(results[m]["seen_accuracy_mean"])
        ax.plot(steps, mean, color=color[m], linewidth=2, marker="o", ms=6, mec="white", mew=1.5, label=m, zorder=3)
        if n > 1:
            sd = np.array(results[m]["seen_accuracy_std"])
            ax.fill_between(steps, mean - sd, mean + sd, color=color[m], alpha=0.12, linewidth=0, zorder=2)
    ax.axhline(1.0, color=INK_2, linewidth=0.9, zorder=1)
    ax.text(n_tasks, 1.0, "chance 1%", va="bottom", ha="right", fontsize=8.5, color=INK_2)
    ax.set(xticks=steps, xlabel="Tasks learned", ylabel="Mean accuracy on tasks seen so far (%)",
           title="Continual-learning progress", ylim=(0, None))
    ax.legend(fontsize=9, loc="upper right")
    save(fig, "continual_learning_progress.png")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    print(f"Wrote plots to {generate_plots(parser.parse_args().directory)}")
