# Copyright (c) 2026 COGNX
# SPDX-License-Identifier: Apache-2.0
# See the LICENSE file at the repository root for the full terms.
"""Split CIFAR-100 Class-IL data: verified loading, fixed class order, task streams.

The official ``cifar-100-python.tar.gz`` archive is read in place (no extraction)
and verified against the published MD5 before any member is parsed. The batches
are Python pickles, so they are decoded with an allow-listed unpickler that can
only rebuild built-in containers and plain NumPy arrays.
"""
import hashlib
import io
import pickle
import tarfile
from pathlib import Path
import urllib.request
import numpy as np

URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
ARCHIVE = "cifar-100-python.tar.gz"
EXPECTED_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
N_CLASSES = 100
N_TASKS = 10
CLASSES_PER_TASK = 10
IMAGE_SHAPE = (3, 32, 32)  # CIFAR's native channel-major layout: R plane, G plane, B plane.
N_INPUT = int(np.prod(IMAGE_SHAPE))
CLASS_ORDER_SEED = 1993
# Fixed class-to-task mapping shared by every method and seed:
# CLASS_ORDER == np.random.RandomState(1993).permutation(100).tolist(); task t
# holds CLASS_ORDER[10t:10t+10]. The literal list is the source of truth and is
# checked against its generator in the tests.
CLASS_ORDER = [
    68, 56, 78, 8, 23, 84, 90, 65, 74, 76, 40, 89, 3, 92, 55, 9, 26, 80, 43, 38,
    58, 70, 77, 1, 85, 19, 17, 50, 28, 53, 13, 81, 45, 82, 6, 59, 83, 16, 15, 44,
    91, 41, 72, 60, 79, 52, 20, 10, 31, 54, 37, 95, 14, 71, 96, 98, 97, 2, 64, 66,
    42, 22, 35, 86, 24, 34, 87, 21, 99, 0, 88, 27, 18, 94, 11, 12, 47, 25, 30, 46,
    62, 69, 36, 61, 7, 63, 75, 5, 32, 4, 51, 48, 73, 93, 39, 67, 29, 49, 57, 33,
]
ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
}


def task_classes():
    """Return the ten disjoint 10-class tasks in training order."""
    return [CLASS_ORDER[t * CLASSES_PER_TASK:(t + 1) * CLASSES_PER_TASK] for t in range(N_TASKS)]


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"Disallowed global in CIFAR batch: {module}.{name}")
        return super().find_class(module, name)


def _load_member(archive, name):
    member = archive.getmember(f"cifar-100-python/{name}")
    if not member.isfile():
        raise ValueError(f"Unexpected CIFAR archive member type: {member.name}")
    payload = archive.extractfile(member).read()
    return _RestrictedUnpickler(io.BytesIO(payload), encoding="bytes").load()


def download_cifar100(directory):
    directory = Path(directory)
    path = directory / ARCHIVE
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        print(f"Downloading CIFAR-100 from {URL} ...", flush=True)
        urllib.request.urlretrieve(URL, temporary)
        temporary.replace(path)
    return path


def load_cifar100(directory):
    """Load the verified archive as uint8 arrays of shape (N, 3072) plus fine labels."""
    path = download_cifar100(directory)
    compressed = path.read_bytes()
    if hashlib.md5(compressed).hexdigest() != EXPECTED_MD5:
        raise ValueError(f"CIFAR-100 checksum mismatch: {path}")
    sha256 = hashlib.sha256(compressed).hexdigest()
    del compressed
    data = {}
    with tarfile.open(path, "r:gz") as archive:
        for split, expected in (("train", 50000), ("test", 10000)):
            batch = _load_member(archive, split)
            images = np.ascontiguousarray(batch[b"data"], dtype=np.uint8)
            labels = np.asarray(batch[b"fine_labels"], dtype=np.uint8)
            if images.shape != (expected, N_INPUT) or labels.shape != (expected,):
                raise ValueError(f"Invalid CIFAR-100 {split} shapes")
            counts = np.bincount(labels, minlength=N_CLASSES)
            if len(counts) != N_CLASSES or not (counts == expected // N_CLASSES).all():
                raise ValueError(f"CIFAR-100 {split} is not class balanced")
            data[f"{split}_img"], data[f"{split}_lbl"] = images, labels
        meta = _load_member(archive, "meta")
    data["class_names"] = [name.decode() for name in meta[b"fine_label_names"]]
    data["hashes"] = {ARCHIVE: sha256}
    return data


def task_indices(labels_train, labels_test, seed, train_per_task=None):
    """Per-task training streams (shuffled per seed) and full per-task test sets.

    Generated once per seed, independently of model RNG; all methods consume the
    identical arrays. ``train_per_task`` keeps the first N of the shuffled stream
    (smoke mode). Test sets are always complete and sorted.
    """
    stream_rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    trains, tests, sizes = [], [], []
    for classes in task_classes():
        train = np.flatnonzero(np.isin(labels_train, classes))
        test = np.flatnonzero(np.isin(labels_test, classes))
        sizes.append({"classes": list(classes), "full_train": len(train), "full_test": len(test)})
        train = stream_rng.permutation(train)
        if train_per_task is not None:
            train = train[:train_per_task]
        trains.append(train)
        tests.append(test)
        sizes[-1].update(train=len(train), test=len(test))
    return trains, tests, sizes
