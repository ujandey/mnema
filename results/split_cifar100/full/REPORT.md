# Split CIFAR-100 baseline report: FULL DATA / RESEARCH PROTOCOL

Config `02f3966c6f050cb8` · 50/50 seed-method runs · seeds 0-9 · created 2026-12-22T19:03:40 UTC · commit `80266100e4d064ec40beb6abf07056574d1921fe`

Class-incremental learning: 10 tasks x 10 classes, one shared 100-way head, no task IDs at inference.
After each task, the full test set of every seen task is evaluated. Values are the mean +/- sample SD (ddof=1) across seeds.

| Method | Final ACC (%) | Forgetting (pp) | Resident arrays (bytes) | Replay buffer |
| --- | ---: | ---: | ---: | ---: |
| Naive MLP | 2.67 +/- 0.47 | 30.44 +/- 0.97 | 3,249,552 | - |
| Replay-300 (Research) | 5.61 +/- 0.41 | 33.61 +/- 0.80 | 4,171,468 | 300 rows / 921,916 B |
| Replay-64KiB | 3.98 +/- 0.36 | 38.39 +/- 1.17 | 3,314,101 | 21 rows / 64,549 B |
| EWC | 2.79 +/- 0.41 | 30.02 +/- 1.31 | 61,741,488 | - |
| DER++-300 | 4.48 +/- 0.48 | 32.26 +/- 1.20 | 4,291,468 | 300 rows / 1,041,916 B |

Final ACC = mean accuracy over all ten tasks after the last task. Forgetting = mean over tasks 1-9 of
(best earlier accuracy - final accuracy), in percentage points. No significance test is claimed.

EWC stability margin: the largest lr*lambda*sum F over all weights, snapshots and seeds is 0.593 (explicit SGD requires < 2).


## Figures

![Final accuracy](plots/final_accuracy.png)
![Forgetting](plots/forgetting.png)
![Continual-learning progress](plots/continual_learning_progress.png)
![Retention matrices](plots/retention_matrices.png)
![Accuracy vs memory](plots/accuracy_vs_memory.png)
![Forgetting vs memory](plots/forgetting_vs_memory.png)

PNG and PDF in `plots/`; regenerate with `python experiments/plot_split_cifar100.py <bundle>`.

## Seen-class accuracy after each task (mean %)

| Method | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive MLP | 28.1 | 12.2 | 11.9 | 7.2 | 7.4 | 5.2 | 3.9 | 4.3 | 3.1 | 2.7 |
| Replay-300 (Research) | 36.0 | 23.0 | 18.1 | 12.1 | 12.7 | 9.3 | 8.5 | 7.3 | 7.0 | 5.6 |
| Replay-64KiB | 34.9 | 16.6 | 15.4 | 8.9 | 9.5 | 6.7 | 5.8 | 5.7 | 4.7 | 4.0 |
| EWC | 28.1 | 12.2 | 11.2 | 6.7 | 7.0 | 5.2 | 3.9 | 4.5 | 3.4 | 2.8 |
| DER++-300 | 31.7 | 18.8 | 14.7 | 9.8 | 11.2 | 7.7 | 7.2 | 6.2 | 5.7 | 4.5 |

## Per seed (final ACC % / forgetting pp)

| Seed | Naive MLP | Replay-300 (Research) | Replay-64KiB | EWC | DER++-300 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.91 / 31.10 | 6.08 / 33.56 | 4.02 / 39.11 | 2.82 / 30.41 | 4.21 / 31.87 |
| 1 | 1.80 / 29.37 | 5.13 / 34.41 | 3.41 / 37.89 | 2.34 / 28.52 | 4.53 / 33.27 |
| 2 | 3.00 / 29.78 | 5.57 / 33.03 | 4.13 / 35.84 | 2.86 / 27.62 | 4.54 / 30.42 |
| 3 | 2.08 / 30.38 | 5.15 / 33.59 | 3.97 / 37.43 | 2.34 / 29.99 | 3.97 / 32.24 |
| 4 | 2.42 / 31.20 | 5.68 / 33.47 | 4.02 / 38.91 | 2.96 / 30.06 | 3.83 / 33.21 |
| 5 | 2.48 / 31.26 | 5.84 / 32.12 | 3.97 / 39.81 | 2.55 / 32.56 | 4.06 / 33.43 |
| 6 | 2.86 / 29.09 | 6.11 / 32.97 | 4.72 / 38.58 | 3.16 / 30.37 | 5.25 / 33.13 |
| 7 | 3.13 / 29.44 | 6.05 / 33.80 | 4.23 / 39.01 | 3.32 / 29.52 | 5.14 / 30.39 |
| 8 | 2.81 / 30.82 | 5.51 / 34.99 | 3.80 / 37.89 | 3.34 / 30.70 | 4.52 / 33.26 |
| 9 | 3.24 / 31.92 | 5.02 / 34.12 | 3.54 / 39.44 | 2.25 / 30.41 | 4.75 / 31.38 |

## Setup

- **Data:** official CIFAR-100 split (MD5 `eb9058c3a382ffc7106e4002c42a8d85`); 5,000 of 5,000 training images per task, all 1,000 test images per task; no validation split.
- **Class order:** `numpy.random.RandomState(1993).permutation(100)`, identical for every method and seed. Full mapping with names in `class_order.json`.
- **Training order:** per-seed permutation of each task's training images, `default_rng(SeedSequence([seed, 101]))`; shared by all methods.
- **Input:** raw 32x32x3 uint8 -> float32 /255, flattened to 3,072; no normalization or augmentation. Replay buffers store the raw uint8 image.
- **Backbone:** MLP 3072-256-100, ReLU, float32, 812,388 parameters, single 100-way head.
- **Training budget:** 1 pass, batch size 1, plain SGD lr=0.01; replay batch 1; 50,000 updates per method.
- **Hyperparameters:** EWC lambda=1 (Fisher from all samples per task); DER++ alpha=0.5, beta=0.5; replay capacity 300. Split-MNIST defaults reused except EWC lambda: 100 and 10 diverge on CIFAR training streams (lr*lambda*F > 2), so lambda is the largest value in {100,10,1,0.1} stable on all seeds' full training streams (experiments/probe_split_cifar100_ewc.py; training data only). Nothing tuned on CIFAR test data.

## 64 KiB replay cap

Each stored row is `image: uint8[3072]` + `label: uint8` = 3,073 bytes. Buffer metadata are two int64 counters (16 bytes). Capacity = floor((65,536 - 16) / 3,073) = **21 rows**; 64,533 + 16 = **64,549 B <= 65,536 B** (headroom 987 B; a further row would exceed the cap). The cap is asserted after every insertion; PRNG internals and Python object headers are excluded, as in Split-MNIST.

## Reproduce

```bash
python -m pip install -r experiments/research_requirements.txt   # Python 3.11.7
python experiments/run_split_cifar100.py --mode full --workers 2
python experiments/report_split_cifar100.py results/split_cifar100/full
```

See [docs/SPLIT_CIFAR100.md](../../../docs/SPLIT_CIFAR100.md) for the full protocol.

## Files

- `config.json`: configuration, dataset hash, source SHA-256, software, commit
- `class_order.json`: class-to-task mapping with class names
- `accuracy_matrices.json`: per-seed, per-method 10x10 accuracy matrices (lower triangular)
- `raw/seed_<s>_<method>.json`: sealed per-run records with memory, prediction digests, replay budget check
- `summaries/summary.json`, `summary.csv`, `per_seed.csv`, `summary_table.md`
