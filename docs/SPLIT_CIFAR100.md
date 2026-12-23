# Split CIFAR-100 protocol

[Documentation index](README.md) · [Split-MNIST protocol](RESEARCH_BENCHMARK.md) · [Full CIFAR report](../results/split_cifar100/full/REPORT.md) · [Smoke report](../results/split_cifar100/smoke/REPORT.md)

This benchmark extends the Split-MNIST research protocol to a harder class-incremental image stream. It runs the five existing dense baselines and MNEMA. MNEMA keeps its Split-MNIST settings except for the input width (3,072) and class count (100).

## Results (full data, seeds 0-9)

Produced by GitHub Actions run [51266674650](https://github.com/ujandey/mnema/actions/runs/51266674650): all 60 seed-method pairs plus the smoke gate and the probe. The downloaded bundle was then re-validated locally against the current source without retraining. Mean +/- sample SD across seeds:

| Method | Final ACC (%) | Forgetting (pp) | Resident arrays (bytes) | Replay buffer |
| --- | ---: | ---: | ---: | ---: |
| Naive MLP | 2.67 +/- 0.47 | 30.44 +/- 0.97 | 3,249,552 | - |
| Replay-300 (Research) | 5.56 +/- 0.47 | 33.66 +/- 0.93 | 4,171,468 | 300 rows / 921,916 B |
| Replay-64KiB | 3.96 +/- 0.42 | 38.22 +/- 1.15 | 3,314,101 | 21 rows / 64,549 B |
| EWC | 2.79 +/- 0.41 | 30.02 +/- 1.31 | 61,741,488 | - |
| DER++-300 | 4.48 +/- 0.48 | 32.26 +/- 1.20 | 4,291,468 | 300 rows / 1,041,916 B |
| MNEMA | 1.01 +/- 0.04 | 7.77 +/- 1.07 | 36,832,860 | FastStore <= 319 rows / 66,352 B peak |

- **MNEMA:** **MNEMA does not work on this benchmark with its Split-MNIST settings.** It ends at chance (1.01 +/- 0.04%). Its low forgetting (7.8 pp) does not mean better retention; it never learns much to forget. Even just after training on a task it is often near 10% on that task, the signature of predicting one class for most images. Its 64 KiB FastStore holds at most 319 rows for 100 classes (about 3 per class, vs about 260 per class on MNIST). It filled within the first task and exceeded its configured budget on 96% of training steps (the known 205- vs 208-byte row accounting mismatch). On Split-MNIST, MNEMA had the lowest forgetting at 77% accuracy; that advantage does not transfer to raw CIFAR pixels unchanged. Read the forgetting-vs-memory plot with this in mind: MNEMA's low point there reflects no learning, not good retention.
- **Baseline accuracy:** every baseline ends below 6% (chance is 1%). Replay-300 > DER++-300 > Replay-64KiB > EWC ~ Naive.
- **Forgetting:** forgetting is measured from each task's best earlier accuracy. Replay methods learn each new task better (higher peaks), so their forgetting is *larger* than Naive's even though their final accuracy is higher.
- **Per seed:** the [full report](../results/split_cifar100/full/REPORT.md) has per-seed values, seen-class curves and the 64 KiB budget check. All 60 accuracy matrices are in [`accuracy_matrices.json`](../results/split_cifar100/full/accuracy_matrices.json).
- **Figures:** the same six figure families as Split-MNIST are in [`results/split_cifar100/full/plots/`](../results/split_cifar100/full/plots/) (PNG + PDF).

![Final accuracy](../results/split_cifar100/full/plots/final_accuracy.png)
![Continual-learning progress](../results/split_cifar100/full/plots/continual_learning_progress.png)
![Retention matrices](../results/split_cifar100/full/plots/retention_matrices.png)

- **Smoke test:** the one-seed run that gates the full runs is in [`results/split_cifar100/smoke/`](../results/split_cifar100/smoke/REPORT.md).

## Data and task stream

| Item | Setting |
| --- | --- |
| Dataset | CIFAR-100, official python archive `cifar-100-python.tar.gz` from <https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz> |
| Integrity | MD5 `eb9058c3a382ffc7106e4002c42a8d85` verified before parsing; SHA-256 recorded in `config.json` |
| Split | Official 50,000 train / 10,000 test images. No validation split; nothing is tuned on test data |
| Labels | 100 fine labels, used directly as output units (coarse labels unused) |
| Tasks | 10 sequential tasks of 10 classes; 5,000 train / 1,000 test images per task |
| Class order | `numpy.random.RandomState(1993).permutation(100)`; task *t* = classes `order[10t:10t+10]`. The literal list lives in [`benchmarks/research_split_cifar100.py`](../benchmarks/research_split_cifar100.py), is tested against its generator, and is saved with class names in each run's `class_order.json`. It is identical for every method and seed |
| Training order | Per seed, each task's training indices are permuted by `default_rng(SeedSequence([seed, 101]))`, generated once and shared by all methods (stream SHA-256 saved per run) |
| Seeds | Full: 0-9 (same seed set as Split-MNIST). Smoke: 0 |

The archive is read in place without extraction. Its pickled batches are decoded with an allow-listed unpickler that can only rebuild built-in containers and plain NumPy arrays.

## Input, backbone and training budget

| Item | Setting |
| --- | --- |
| Stored representation | Raw uint8 RGB, 3,072 values per image in CIFAR order (1,024 R, 1,024 G, 1,024 B; each 32x32 row-major) |
| Model input | float32 `x / 255` in [0, 1], flattened 3,072-vector. No mean/std normalization, no augmentation |
| Backbone | The Split-MNIST `ResearchMLP` family widened to 3072-256-100: ReLU, float32, He-normal init from `np.random.seed(seed)`; 812,388 parameters (3,249,552 bytes) |
| Head | One shared 100-way softmax over all classes from the start; no task masking or task-ID input |
| Budget | One online pass, batch size 1, plain SGD with constant lr 0.01: 50,000 updates per method (smoke: 1,000 images per task, 10,000 updates) |
| Replay | Reservoir sampling, one replay item per step drawn before insertion (DER++: two independent draws) |

The runner uses [allocation-free subclasses](../experiments/split_cifar100_models.py) of the baseline classes. They execute the same float32 operations in the same order but reuse scratch arrays, which avoids a page-fault bottleneck for 3 MB temporaries on Windows. [`tests/test_research_cifar.py`](../tests/test_research_cifar.py) checks that their parameters and Fisher matrices are bitwise identical to the reference implementations.

## Methods and hyperparameters

| Method | Setting |
| --- | --- |
| Naive MLP | Cross-entropy on the current image only |
| Replay-300 (Research) | 300-item reservoir; mean CE over current + one replayed image |
| Replay-64KiB | Same as Replay-300, capacity derived from a 65,536-byte cap (see below) |
| EWC | Task-wise diagonal empirical Fisher from all 5,000 training images of each task (none after the last task); **lambda = 1** |
| DER++-300 | 300-item reservoir storing logits; CE + 0.5 * logit MSE (over 100 logits) + 0.5 * replay CE |
| MNEMA | Split-MNIST configuration (`n_s` 16,384, `k` 64, TTFS encoder T=16, 64 KiB FastStore budget) with `n_in` 3,072 and `d` 100. Evaluated one image at a time from an identical restored checkpoint (Split-MNIST semantics, generalized to 100 classes), with a reverse-order check at the final checkpoint. FastStore occupancy is recorded after every training sample |

All values are the Split-MNIST defaults except EWC lambda. Explicit SGD on the quadratic EWC penalty is only stable while `lr * lambda * sum_t F_t < 2` for every weight, and CIFAR Fisher values are much larger than MNIST's:

- **lambda = 100 (MNIST default):** the one-seed smoke test diverged. After task 1 the worst weight had `0.01 * 100 * F = 3.67`, and the weights became non-finite in task 2.
- **lambda = 10:** a first selection using only the seed-0 *smoke* stream (worst gain 0.98) was not robust. In the first GitHub Actions run, seeds 1 and 3 diverged on the full training stream in task 6. The eight seeds that finished already reached gains of 0.72-1.27.
- **lambda = 1 (used):** [`probe_split_cifar100_ewc.py`](../experiments/probe_split_cifar100_ewc.py) now walks the grid {100, 10, 1, 0.1} in descending order on **every seed's full training stream**. It rejects a value at its first divergent seed and selects the first value that stays finite on all ten.

The probe never reads test data. Its record is `results/split_cifar100/ewc_lambda_probe.json`, and every EWC run also stores its own `ewc_max_step_gain_after_task`.

## 64 KiB replay cap

A stored CIFAR replay row is a structured record `image: uint8[3072]` + `label: uint8` = 3,073 bytes (no padding). The buffer's only data-dependent metadata are two int64 counters (items seen, items stored) = 16 bytes. Capacity is therefore floor((65,536 - 16) / 3,073) = **21 rows**: 21 x 3,073 + 16 = **64,549 bytes <= 65,536** (987 bytes headroom; a 22nd row would need 67,622). The cap is asserted at construction and after every insertion, and each run saves the check as `replay_budget_check`. As in Split-MNIST, PRNG state and Python object headers are excluded. For comparison, Replay-300 allocates 921,916 bytes and DER++-300 1,041,916 bytes (3,473-byte rows including 100 float32 logits).

On MNIST the same cap holds 83 rows of 785 bytes. On CIFAR it holds 21 images, about one every five classes.

## Evaluation and metrics

After training on task *t*, every seen task *j <= t* is evaluated on its full 1,000-image test set. Inference is batched (1,000 images), label-free and task-ID-free, taking the argmax over all 100 logits. A full state hash, including RNG state, is checked to be unchanged by evaluation. Unseen tasks are not evaluated, so each 10x10 accuracy matrix `R` is lower triangular (`null` above the diagonal).

- **Final average accuracy** = mean_j R[9, j] (equal to accuracy over all 10,000 test images).
- **Forgetting** = mean over j = 0..8 of (max_{t=j..8} R[t, j] - R[9, j]), in percentage points; negative values are kept.
- Aggregates are the mean and sample SD (ddof = 1) across seeds. No significance test is claimed.

## Reproduce

From the repository root, using the [research environment](GETTING_STARTED.md) (Python 3.11.7, NumPy 2.2.6). The archive (~169 MB) is downloaded to `data/cifar-100/` on first use; `data/` is not tracked.

```bash
# 1. Unit tests (synthetic data, no download)
python -m unittest tests.test_research_cifar -v

# 2. EWC lambda probe (training data only, full streams, seeds 0-9; long on Windows)
python experiments/probe_split_cifar100_ewc.py

# 3. One-seed smoke test -> results/split_cifar100/smoke/
python experiments/run_split_cifar100.py --mode smoke

# 4. Full comparison, seeds 0-9 -> results/split_cifar100/full/
python experiments/run_split_cifar100.py --mode full --workers 2
```

`--workers N` runs seed-method pairs in parallel processes. Each pair is deterministic and independent, so results do not depend on N. Rerunning a command resumes: valid sealed raw files are skipped. A changed configuration, source or environment is refused; move the old directory aside or pass `--output`. Other options: `--only-seed` / `--only-method` (run one shard, no report), `--seeds`, `--smoke-train`, `--lr`, `--ewc-lambda`, `--fisher-samples`, `--der-alpha`, `--der-beta`, `--data-dir` (see `--help`).

### On GitHub Actions

[`.github/workflows/split-cifar100.yml`](../.github/workflows/split-cifar100.yml) runs the whole protocol on GitHub-hosted Ubuntu runners:

1. **smoke**: research unit tests, then the one-seed smoke test (artifact `split-cifar100-smoke`).
2. **ewc-probe**: the lambda stability probe (artifact `split-cifar100-ewc-probe`), in parallel.
3. **full**: starts only after the smoke test passes. A 10-seed x 5-method matrix of 50 jobs, each running `run_split_cifar100.py --mode full --only-seed S --only-method M`.
4. **collect**: checks that all 50 shards share one config ID, merges them and reruns the runner. Every pair must be resumed from its shard; any retraining fails the job. It then writes the report to the job summary and uploads `split-cifar100-full`.

Trigger it from the Actions tab (*Run workflow*, once the file is on the default branch), or by pushing a tag:

```bash
git tag split-cifar100-run-1 && git push origin split-cifar100-run-1
gh run download <run-id> -n split-cifar100-full -D results/split_cifar100/full
```

The CIFAR archive is cached between jobs and re-verified against its MD5. Host details (`platform`, `processor`) are recorded in `config.json` and in every raw result but are excluded from the config ID, so shards from different runner kernels merge; Python and NumPy versions remain part of the ID.

## Outputs

`results/split_cifar100/<mode>/`, separate from the Split-MNIST bundles:

| File | Content |
| --- | --- |
| `config.json` | Dataset hash, class order, representation, backbone, budget, hyperparameters, protocol, source SHA-256, software, commit |
| `class_order.json` | Class-to-task mapping with class names |
| `accuracy_matrices.json` | Per-seed, per-method 10x10 accuracy matrices |
| `raw/seed_<s>_<method>.json` | Sealed run record: matrix, metrics, prediction digests, memory per task, replay budget check, EWC gains, timing |
| `summaries/summary.json`, `summary.csv`, `summary_table.md` | Mean / sample SD of final accuracy and forgetting, mean matrices, seen-class curves, memory |
| `plots/` | Final accuracy, forgetting, progress curves, retention matrices, accuracy/forgetting vs memory (PNG + PDF) |
| `REPORT.md` | Human-readable report |

## Reproducibility across CPUs

Naive, EWC and DER++ train on one image per step; their results were bitwise identical across two separate CI runs. Replay-300 and Replay-64KiB train on a batch of two (current + replayed image). OpenBLAS's AVX-512 kernel (`SkylakeX`, Intel runners) rounds that batch-2 product differently from the `Haswell`/`Zen` kernels (AMD runners). This was checked directly by forcing `OPENBLAS_CORETYPE` on identical inputs. Over 50,000 SGD steps a last-bit difference can change the final model. Between the five-method run (51142580392) and this run, 3 of 20 replay seed runs landed on different CPU types and differ: Replay-300 seed 8 moved from 5.51 to 4.93%, and Replay-64KiB seeds 1 and 9 moved by about 0.3 points. The means moved by 0.05 and 0.02 points, well inside one seed SD. To pin results across runner types, set `OPENBLAS_CORETYPE=Haswell` (supported on both Intel and AMD x86-64).

## Limitations

- These are weak, CPU-only baselines: a raw-pixel MLP, a single pass and batch size 1. They establish a reproducible reference point under the same protocol as Split-MNIST, not state-of-the-art CIFAR-100 accuracy, which typically uses convolutional backbones, multiple epochs and augmentation.
- Hyperparameters are not tuned for CIFAR beyond the EWC stability fix. MNEMA's settings are untouched; scaling its FastStore budget with the class count, adapting its encoder to dense natural images, or feeding it learned features are open follow-ups. Each would be a separately labelled experiment.
- Memory figures are NumPy array payloads; they exclude interpreter overhead and the dataset.
