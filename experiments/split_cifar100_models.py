# Copyright (c) 2026 COGNX
# SPDX-License-Identifier: Apache-2.0
# See the LICENSE file at the repository root for the full terms.
"""Allocation-free variants of the research baselines for 3072-input CIFAR runs.

Each class performs the SAME float32 operations in the SAME order as its parent
in ``baselines/`` but writes large temporaries into preallocated scratch arrays.
On Windows every fresh multi-megabyte NumPy temporary is a new virtual
allocation whose page faults dominated the step time (about 9 ms per MLP step).
``tests/test_research_cifar.py`` asserts bitwise-identical parameters against the
reference classes, so results are those of the unmodified baselines.

Scratch arrays are transient workspace (the reference allocates the same arrays
per step). They live in a ``__slots__`` holder that memory accounting does not
walk and that pickles as empty, so resident-memory and state-hash definitions
match the Split-MNIST protocol.
"""
import numpy as np
from baselines.research_mlp import ResearchMLP, normalize
from baselines.research_replay import ReplayMLP
from baselines.ewc import EWC
from baselines.derpp import DERPP
from experiments.research_state import CheckpointInference

RING = 3  # max simultaneously live gradient dicts in any parent observe() (DER++: 3)


class _Scratch:
    __slots__ = ("ring", "position", "step", "finite", "penalty", "difference", "product")

    def __reduce__(self):
        return (_Scratch, ())


class FastUpdatesMixin:
    def _scratch(self):
        scratch = getattr(self, "_workspace", None)
        if scratch is None or not hasattr(scratch, "ring"):
            scratch = _Scratch()
            params = self.parameters()
            like = lambda: {k: np.empty_like(v) for k, v in params.items()}
            scratch.ring = [like() for _ in range(RING)]
            scratch.position = 0
            scratch.step = like()
            scratch.finite = {k: np.empty(v.shape, dtype=bool) for k, v in params.items()}
            scratch.penalty, scratch.difference, scratch.product = like(), like(), like()
            self._workspace = scratch
        return scratch

    def gradients(self, x, d_logits, h):
        scratch = self._scratch()
        out = scratch.ring[scratch.position]
        scratch.position = (scratch.position + 1) % RING
        x = np.asarray(x, dtype=np.float32).reshape(-1, self.n_in)
        dh = (d_logits @ self.W2.T) * (h > 0)
        np.matmul(x.T, dh, out=out["W1"])
        np.sum(dh, axis=0, out=out["b1"])
        np.matmul(h.T, d_logits, out=out["W2"])
        np.sum(d_logits, axis=0, out=out["b2"])
        return out

    def apply_gradients(self, gradients):
        scratch = self._scratch()
        for name, parameter in self.parameters().items():
            step = scratch.step[name]
            np.multiply(gradients[name], self.lr, out=step)  # == self.lr * gradient (float32)
            parameter -= step
            if not np.isfinite(parameter, out=scratch.finite[name]).all():
                raise FloatingPointError(f"Non-finite MLP parameter: {name}")
        self.updates += 1


class FastMLP(FastUpdatesMixin, ResearchMLP):
    pass


class FastReplayMLP(FastUpdatesMixin, ReplayMLP):
    pass


class FastDERPP(FastUpdatesMixin, DERPP):
    pass


class FastEWC(FastUpdatesMixin, EWC):
    def penalty_gradients(self):
        scratch = self._scratch()
        result = scratch.penalty
        for value in result.values():
            value.fill(0)
        # Same expression order as EWC: (lambda * F) * (theta - theta*), summed task by task.
        for fisher, optimum in zip(self.fishers, self.optima):
            for name, parameter in self.parameters().items():
                np.subtract(parameter, optimum[name], out=scratch.difference[name])
                np.multiply(fisher[name], self.ewc_lambda, out=scratch.product[name])
                np.multiply(scratch.product[name], scratch.difference[name], out=scratch.product[name])
                result[name] += scratch.product[name]
        return result

    def consolidate(self, raw_images, labels, indices):
        if len(indices) == 0:
            raise ValueError("Fisher estimation needs training samples")
        scratch = self._scratch()
        fisher = {k: np.zeros_like(v) for k, v in self.parameters().items()}
        for index in indices:
            gradient, _ = self.ce_gradients(normalize(raw_images[index]), [int(labels[index])])
            for name in fisher:
                square = scratch.product[name]
                np.square(gradient[name], out=square)
                np.divide(square, len(indices), out=square)
                fisher[name] += square
        self.fishers.append(fisher)
        self.optima.append({k: v.copy() for k, v in self.parameters().items()})
        self.fisher_sample_counts.append(len(indices))


class ClassCountCheckpointInference(CheckpointInference):
    """Split-MNIST checkpoint-isolated MNEMA inference, generalized from 10 to n classes.

    Identical restoration semantics: every image starts from the same trained
    checkpoint, including RNG state. Only the output-shape assertions change.
    """
    def __init__(self, model, n_classes):
        super().__init__(model)
        self.n_classes = n_classes

    def predict(self, raw_image, instrument=None):
        try:
            output = self.model.step(normalize(raw_image), is_training=False, instrument=instrument)
            probabilities = np.asarray(output["probabilities"])
            assert probabilities.shape == (self.n_classes,) and np.isfinite(probabilities).all()
            prediction = int(output["prediction"])
            assert 0 <= prediction < self.n_classes
            return prediction
        finally:
            self.restore()
