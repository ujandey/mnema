# Split CIFAR-100 baseline report: SMOKE TEST (one seed, reduced training stream)

Config `d807299447ed97fa` · 6/6 seed-method runs · seed 0 · created 2026-12-23T06:42:58 UTC · commit `300d8e760d842698c698174a8a6cad86b05d541d`

Class-incremental learning: 10 tasks x 10 classes, one shared 100-way head, no task IDs at inference.
After each task, the full test set of every seen task is evaluated. Values are the mean +/- sample SD (ddof=1) across seeds.

| Method | Final ACC (%) | Forgetting (pp) | Resident arrays (bytes) | Replay buffer |
| --- | ---: | ---: | ---: | ---: |
| Naive MLP | 2.40 (n=1) | 25.28 (n=1) | 3,249,552 | - |
| Replay-300 (Research) | 4.76 (n=1) | 26.33 (n=1) | 4,171,468 | 300 rows / 921,916 B |
| Replay-64KiB | 3.57 (n=1) | 30.41 (n=1) | 3,314,101 | 21 rows / 64,549 B |
| EWC | 2.66 (n=1) | 22.97 (n=1) | 61,741,488 | - |
| DER++-300 | 3.63 (n=1) | 26.23 (n=1) | 4,291,468 | 300 rows / 1,041,916 B |
| MNEMA | 1.03 (n=1) | 5.20 (n=1) | 36,832,860 | FastStore <= 319 rows / 66,352 B peak |

Final ACC = mean accuracy over all ten tasks after the last task. Forgetting = mean over tasks 1-9 of
(best earlier accuracy - final accuracy), in percentage points. No significance test is claimed.

EWC stability margin: the largest lr*lambda*sum F over all weights, snapshots and seeds is 0.103 (explicit SGD requires < 2).

MNEMA uses its Split-MNIST settings with n_in=3072 and d=100. Split-MNIST MNEMA settings unchanged except n_in=3072 and d=100. The configured 64 KiB FastStore budget counts 2*d+5 = 205 bytes per row (actual 208), i.e. at most 319 active rows for 100 classes; MNEMA's other state (cortex, eligibility, separator) is reported separately. MNEMA is evaluated one image at a time from an identical restored checkpoint; the dense baselines use batched inference.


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
| Naive MLP | 22.8 | 9.8 | 8.8 | 5.7 | 5.8 | 4.8 | 3.9 | 3.3 | 2.8 | 2.4 |
| Replay-300 (Research) | 28.3 | 14.5 | 13.3 | 8.5 | 10.3 | 7.6 | 7.2 | 5.6 | 6.6 | 4.8 |
| Replay-64KiB | 27.5 | 12.8 | 12.2 | 7.8 | 8.6 | 5.9 | 4.7 | 4.2 | 3.9 | 3.6 |
| EWC | 22.8 | 9.0 | 8.6 | 5.9 | 6.3 | 4.6 | 3.0 | 2.4 | 2.3 | 2.7 |
| DER++-300 | 24.6 | 9.2 | 11.6 | 8.7 | 8.3 | 5.4 | 6.4 | 4.5 | 3.7 | 3.6 |
| MNEMA | 0.1 | 0.6 | 3.5 | 2.3 | 0.6 | 1.7 | 1.4 | 1.4 | 1.1 | 1.0 |

## Per seed (final ACC % / forgetting pp)

| Seed | Naive MLP | Replay-300 (Research) | Replay-64KiB | EWC | DER++-300 | MNEMA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.40 / 25.28 | 4.76 / 26.33 | 3.57 / 30.41 | 2.66 / 22.97 | 3.63 / 26.23 | 1.03 / 5.20 |

## Setup

- **Data:** official CIFAR-100 split (MD5 `eb9058c3a382ffc7106e4002c42a8d85`); 1,000 of 5,000 training images per task, all 1,000 test images per task; no validation split.
- **Class order:** `numpy.random.RandomState(1993).permutation(100)`, identical for every method and seed. Full mapping with names in `class_order.json`.
- **Training order:** per-seed permutation of each task's training images, `default_rng(SeedSequence([seed, 101]))`; shared by all methods.
- **Input:** raw 32x32x3 uint8 -> float32 /255, flattened to 3,072; no normalization or augmentation. Replay buffers store the raw uint8 image.
- **Backbone:** MLP 3072-256-100, ReLU, float32, 812,388 parameters, single 100-way head.
- **Training budget:** 1 pass, batch size 1, plain SGD lr=0.01; replay batch 1; 10,000 updates per method.
- **Hyperparameters:** EWC lambda=1 (Fisher from all samples per task); DER++ alpha=0.5, beta=0.5; replay capacity 300. Split-MNIST defaults reused except EWC lambda: 100 and 10 diverge on CIFAR training streams (lr*lambda*F > 2), so lambda is the largest value in {100,10,1,0.1} stable on all seeds' full training streams (experiments/probe_split_cifar100_ewc.py; training data only). Nothing tuned on CIFAR test data.

## 64 KiB replay cap

Each stored row is `image: uint8[3072]` + `label: uint8` = 3,073 bytes. Buffer metadata are two int64 counters (16 bytes). Capacity = floor((65,536 - 16) / 3,073) = **21 rows**; 64,533 + 16 = **64,549 B <= 65,536 B** (headroom 987 B; a further row would exceed the cap). The cap is asserted after every insertion; PRNG internals and Python object headers are excluded, as in Split-MNIST.

## Reproduce

```bash
python -m pip install -r experiments/research_requirements.txt   # Python 3.11.7
python experiments/run_split_cifar100.py --mode smoke --workers 2
python experiments/report_split_cifar100.py results/split_cifar100/smoke
```

See [docs/SPLIT_CIFAR100.md](../../../docs/SPLIT_CIFAR100.md) for the full protocol.

## Files

- `config.json`: configuration, dataset hash, source SHA-256, software, commit
- `class_order.json`: class-to-task mapping with class names
- `accuracy_matrices.json`: per-seed, per-method 10x10 accuracy matrices (lower triangular)
- `raw/seed_<s>_<method>.json`: sealed per-run records with memory, prediction digests, replay budget check
- `summaries/summary.json`, `summary.csv`, `per_seed.csv`, `summary_table.md`
