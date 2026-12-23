"""Split CIFAR-100 protocol checks on synthetic data (no download, no full run)."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import io
import json
import pickle
import tarfile
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from baselines.research_mlp import ResearchMLP
from baselines.research_replay import ReplayMLP
from baselines.ewc import EWC
from baselines.derpp import DERPP
from benchmarks import research_split_cifar100 as cifar
from experiments import run_split_cifar100 as runner
from experiments.research_memory import memory_report
from experiments.research_state import state_hash
from experiments.split_cifar100_models import FastMLP, FastReplayMLP, FastEWC, FastDERPP


def synthetic(train_per_class=6, test_per_class=2, seed=0):
    rng = np.random.default_rng(seed)
    make = lambda n: (rng.integers(0, 256, (n * 100, cifar.N_INPUT), dtype=np.uint8),
                      np.repeat(np.arange(100, dtype=np.uint8), n))
    (train_img, train_lbl), (test_img, test_lbl) = make(train_per_class), make(test_per_class)
    return {"train_img": train_img, "train_lbl": train_lbl, "test_img": test_img, "test_lbl": test_lbl,
            "class_names": [f"c{i}" for i in range(100)], "hashes": {"synthetic": "0"}}


class ClassOrderAndStreamTests(unittest.TestCase):
    def test_class_order_is_fixed_permutation_split_into_ten_tasks(self):
        self.assertEqual(cifar.CLASS_ORDER, np.random.RandomState(cifar.CLASS_ORDER_SEED).permutation(100).tolist())
        tasks = cifar.task_classes()
        self.assertEqual(len(tasks), 10)
        self.assertTrue(all(len(t) == 10 for t in tasks))
        self.assertEqual(sorted(c for t in tasks for c in t), list(range(100)))

    def test_streams_are_seeded_disjoint_and_shared(self):
        data = synthetic()
        a, tests, sizes = cifar.task_indices(data["train_lbl"], data["test_lbl"], 3)
        b, _, _ = cifar.task_indices(data["train_lbl"], data["test_lbl"], 3)
        c, _, _ = cifar.task_indices(data["train_lbl"], data["test_lbl"], 4)
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))
        self.assertFalse(all(np.array_equal(x, y) for x, y in zip(a, c)))
        for classes, train, test in zip(cifar.task_classes(), a, tests):
            self.assertEqual(set(data["train_lbl"][train]), set(classes))
            self.assertEqual(set(data["test_lbl"][test]), set(classes))
            self.assertEqual(len(train), 60)
        smoke, _, _ = cifar.task_indices(data["train_lbl"], data["test_lbl"], 3, train_per_task=7)
        self.assertTrue(all(np.array_equal(s, x[:7]) for s, x in zip(smoke, a)))

    def test_loader_rejects_disallowed_pickle_globals(self):
        payload = pickle.dumps({b"data": os.system})  # would import a callable
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                info = tarfile.TarInfo("cifar-100-python/train")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            with tarfile.open(path, "r:gz") as archive, self.assertRaises(pickle.UnpicklingError):
                cifar._load_member(archive, "train")


class MetricTests(unittest.TestCase):
    def test_lower_triangular_metrics(self):
        matrix = [[None] * 10 for _ in range(10)]
        for t in range(10):
            for j in range(t + 1):
                matrix[t][j] = 0.9 if t == j else 0.1
        m = runner.metrics(matrix)
        self.assertAlmostEqual(m["final_acc"], (0.1 * 9 + 0.9) / 10 * 100)
        self.assertAlmostEqual(m["forgetting"], 80.0)
        self.assertEqual(len(m["forgetting_per_task"]), 9)
        self.assertAlmostEqual(m["seen_accuracy"][0], 90.0)
        matrix[0][1] = 0.5
        with self.assertRaises(AssertionError):
            runner.metrics(matrix)

    def test_negative_forgetting_is_kept(self):
        matrix = [[0.2, None], [0.6, 0.7]]
        self.assertAlmostEqual(runner.metrics(matrix)["forgetting"], -40.0)


class BudgetTests(unittest.TestCase):
    def test_64kib_replay_cap_with_cifar_rows_and_metadata(self):
        model = runner.build_model("Replay-64KiB", 0, {"hyperparameters": {"lr": 0.01, "replay_capacity": 300}})
        check = runner.replay_budget_check(model)
        self.assertEqual(check["row_itemsize_bytes"], 3072 + 1)
        self.assertEqual(check["metadata_counters_bytes"], 16)
        self.assertEqual(check["capacity_rows"], (65536 - 16) // 3073)
        self.assertEqual(check["capacity_rows"], 21)
        self.assertLessEqual(check["total_bytes"], 65536)
        self.assertFalse(check["one_more_row_fits"])
        self.assertEqual(memory_report(model)["buffer_bytes"], check["total_bytes"])

    def test_scratch_is_excluded_from_memory_and_state_hash(self):
        np.random.seed(0)
        model = FastReplayMLP(n_in=12, n_hidden=5, n_out=4, seed=1)
        before = memory_report(model)["total_resident_array_bytes"]
        model.observe(np.arange(12, dtype=np.uint8), 2)
        model.observe(np.arange(12, dtype=np.uint8), 1)
        self.assertEqual(memory_report(model)["total_resident_array_bytes"], before)
        digest = state_hash(model)
        model._workspace.position = (model._workspace.position + 1) % 3
        self.assertEqual(state_hash(model), digest)


class FastEquivalenceTests(unittest.TestCase):
    def test_fast_variants_are_bitwise_identical(self):
        rng = np.random.default_rng(7)
        images = rng.integers(0, 256, (90, 48), dtype=np.uint8)
        labels = rng.integers(0, 12, 90)
        shape = dict(n_in=48, n_hidden=16, n_out=12, lr=0.05)
        cases = [(ResearchMLP, FastMLP, {}), (ReplayMLP, FastReplayMLP, {"seed": 4, "capacity": 9}),
                 (DERPP, FastDERPP, {"seed": 4, "capacity": 9}), (EWC, FastEWC, {"ewc_lambda": 3.0})]
        for reference, fast, extra in cases:
            models = []
            for cls in (reference, fast):
                np.random.seed(11)
                model = cls(**shape, **extra)
                for segment in (range(0, 30), range(30, 60), range(60, 90)):
                    for i in segment:
                        model.observe(images[i], int(labels[i]))
                    if isinstance(model, EWC):
                        model.consolidate(images, labels, np.array(segment))
                models.append(model)
            ref, new = models
            with self.subTest(method=reference.__name__):
                for name in ResearchMLP.param_names:
                    self.assertTrue(np.array_equal(getattr(ref, name), getattr(new, name)))
                self.assertEqual(ref.updates, new.updates)
                if isinstance(ref, EWC):
                    for f, g in zip(ref.fishers, new.fishers):
                        self.assertTrue(all(np.array_equal(f[k], g[k]) for k in f))


class EndToEndTests(unittest.TestCase):
    def test_synthetic_run_resume_and_report(self):
        data = synthetic()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(cifar, "load_cifar100", return_value=data), \
                patch.object(runner, "HIDDEN", 8), \
                patch.dict(runner.MNEMA_PARAMETERS, {"n_s": 512, "k": 16}):
            out = Path(directory) / "smoke"
            argv = ["--mode", "smoke", "--smoke-train", "20", "--output", str(out), "--fisher-samples", "5"]
            runner.main(argv)
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["class_order"]["order"], cifar.CLASS_ORDER)
            self.assertFalse(config["protocol"]["task_id_at_inference"])
            summary = json.loads((out / "summaries/summary.json").read_text())
            self.assertTrue(summary["complete"])
            self.assertEqual(set(summary["methods"]), set(runner.METHODS))
            matrices = json.loads((out / "accuracy_matrices.json").read_text())["matrices"]["seed_0"]
            for method, matrix in matrices.items():
                self.assertEqual(len(matrix), 10)
                self.assertTrue(all(v is None for t, row in enumerate(matrix) for v in row[t + 1:]))
            mnema = json.loads((out / "raw/seed_0_mnema.json").read_text())
            self.assertEqual(mnema["faststore_monitor"]["observations"], 200)
            self.assertIsNotNone(mnema["memory_final"].get("actual_active_payload_bytes"))
            raw = json.loads((out / "raw/seed_0_replay64kib.json").read_text())
            self.assertLessEqual(raw["replay_budget_check"]["total_bytes"], 65536)
            self.assertEqual(raw["evaluation_samples"], sum(20 * (t + 1) for t in range(10)))
            self.assertTrue((out / "REPORT.md").exists() and (out / "summaries/summary.csv").exists())
            with patch.object(runner, "run_one", side_effect=AssertionError("should resume")):
                runner.main(argv)
            with self.assertRaises(ValueError):
                runner.main(argv[:-1] + ["6"])

            # CI layout: one shard per method, merged into a fresh directory, then resumed.
            merged = Path(directory) / "merged"
            base = ["--mode", "smoke", "--smoke-train", "20", "--fisher-samples", "5"]
            for slug in runner.METHODS.values():
                shard = Path(directory) / f"shard_{slug}"
                runner.main(base + ["--output", str(shard), "--only-seed", "0", "--only-method", slug])
                self.assertEqual(json.loads((shard / "status.json").read_text())["status"], "shard complete")
                self.assertEqual(len(list((shard / "raw").glob("*.json"))), 1)
                (merged / "raw").mkdir(parents=True, exist_ok=True)
                (merged / "config.json").write_bytes((shard / "config.json").read_bytes())
                for path in (shard / "raw").glob("*.json"):
                    (merged / "raw" / path.name).write_bytes(path.read_bytes())
            with patch.object(runner, "run_one", side_effect=AssertionError("should resume")):
                runner.main(base + ["--output", str(merged)])
            merged_summary = json.loads((merged / "summaries/summary.json").read_text())
            self.assertTrue(merged_summary["complete"])
            for method in runner.METHODS:
                self.assertEqual(merged_summary["methods"][method]["final_acc"],
                                 summary["methods"][method]["final_acc"])


if __name__ == "__main__":
    unittest.main()
