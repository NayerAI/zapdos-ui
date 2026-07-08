"""Core side-channel leakage analysis.

The central question is: *how much does a power/EM trace leak about the
operator (mnemonic) of the instruction being executed?*  The primary tool is
**NICV** (Normalised Inter-Class Variance, Bhasin et al. 2014):

    NICV(t) = Var_Y( E[X_t | Y] ) / Var( X_t )

where ``X_t`` is the trace value at sample ``t`` and ``Y`` is the class label
(here, the operator).  NICV lies in ``[0, 1]``; ``1`` means the operator is
perfectly determined by that sample, ``0`` means no linear leakage.

Everything is computed from **per-class running moments** (count, sum,
sum-of-squares per sample) so the whole dataset can be streamed once with
``O(n_classes * n_points)`` memory, regardless of how many thousands of npz
files are uploaded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config


# ---------------------------------------------------------------------------
# Instruction decoding & operator extraction
# ---------------------------------------------------------------------------
def decode_instructions(raw) -> List[str]:
    """Turn an npz ``instructions`` entry into a list of instruction lines.

    The user's data casts to a string like ``"add r5, r6\\nnop\\n..."``.  We
    accept the many ways numpy might store that: a byte array, an object/str
    array of per-line strings, a 0-d string, or a plain string.
    """
    text: str
    arr = np.asarray(raw)

    if arr.dtype.kind in ("U", "S", "O"):
        if arr.ndim == 0:
            item = arr.item()
            text = item.decode("utf-8", "replace") if isinstance(item, bytes) else str(item)
        else:
            parts = []
            for x in arr.ravel().tolist():
                if isinstance(x, bytes):
                    parts.append(x.decode("utf-8", "replace"))
                else:
                    parts.append(str(x))
            # Each element might itself already be a full line, or the whole
            # thing might be one element containing newlines — join then split.
            text = "\n".join(parts)
    elif arr.dtype.kind in ("u", "i"):
        # Raw byte values -> decode as UTF-8 text.
        text = bytes(arr.astype(np.uint8).ravel().tolist()).decode("utf-8", "replace")
    else:
        text = str(raw)

    lines = [ln.strip() for ln in text.replace("\r", "\n").split("\n")]
    return [ln for ln in lines if ln]


_OPERATOR_RE = re.compile(r"^[.\w]+")


def operator_of(instruction: str) -> str:
    """Extract the operator / mnemonic (first token) of an instruction line."""
    m = _OPERATOR_RE.match(instruction.strip())
    return m.group(0).lower() if m else "?"


# ---------------------------------------------------------------------------
# Aligning a trace array to its instruction sequence
# ---------------------------------------------------------------------------
@dataclass
class Alignment:
    """Result of aligning one npz's traces to its instructions."""
    segments: List[np.ndarray]      # per instruction: (n_recordings, seg_len)
    layout: str                     # human-readable description of the mapping


def align_traces_to_instructions(traces: np.ndarray, n_instr: int) -> Alignment:
    """Map a ``traces`` array onto ``n_instr`` instructions.

    Handles the realistic layouts we might encounter:

    * 3-D ``(n_instr, R, S)`` in any axis order  -> already segmented per
      instruction with ``R`` recordings of ``S`` samples.
    * 2-D ``(R, total)`` with ``R`` recordings of the *whole* sequence
      -> the sample axis is split into ``n_instr`` equal windows.
    * 2-D ``(n_instr, S)`` -> one recording per instruction.
    * 1-D ``(total,)`` -> a single recording split into ``n_instr`` windows.

    Returns a list of ``(n_recordings, seg_len)`` float arrays, one per
    instruction, plus a description of the interpretation used.
    """
    traces = np.asarray(traces, dtype=np.float64)
    shape = traces.shape

    def segment_axis(a: np.ndarray, sample_axis_len: int) -> List[np.ndarray]:
        seg_len = sample_axis_len // n_instr
        if seg_len == 0:
            raise ValueError(
                f"trace too short ({sample_axis_len}) for {n_instr} instructions"
            )
        return [a[:, i * seg_len:(i + 1) * seg_len] for i in range(n_instr)]

    if traces.ndim == 3:
        # Identify the instruction axis (size == n_instr) and recordings axis.
        axes = list(range(3))
        instr_axis = next((ax for ax in axes if shape[ax] == n_instr), None)
        if instr_axis is None:
            # Fall back to the largest axis as instruction axis.
            instr_axis = int(np.argmax(shape))
        rest = [ax for ax in axes if ax != instr_axis]
        # Prefer an axis of size 25 (or the smaller one) as recordings axis.
        rec_axis = next((ax for ax in rest if shape[ax] == 25), None)
        if rec_axis is None:
            rec_axis = rest[0] if shape[rest[0]] <= shape[rest[1]] else rest[1]
        samp_axis = [ax for ax in rest if ax != rec_axis][0]
        t = np.transpose(traces, (instr_axis, rec_axis, samp_axis))
        segs = [t[i] for i in range(n_instr)]
        return Alignment(segs, f"3D {shape} -> per-instruction (R={t.shape[1]}, S={t.shape[2]})")

    if traces.ndim == 2:
        a, b = shape
        # (R, total) with R recordings of the whole sequence.
        if a == 25 and b != n_instr:
            return Alignment(segment_axis(traces, b),
                             f"2D {shape}: 25 recordings of full sequence, split into {n_instr} windows")
        if b == 25 and a != n_instr:
            return Alignment(segment_axis(traces.T, a),
                             f"2D {shape}: 25 recordings (axis 1) of full sequence, split into {n_instr} windows")
        # (n_instr, S): one recording per instruction.
        if a == n_instr:
            return Alignment([traces[i][None, :] for i in range(n_instr)],
                             f"2D {shape}: one recording per instruction")
        if b == n_instr:
            tt = traces.T
            return Alignment([tt[i][None, :] for i in range(n_instr)],
                             f"2D {shape}: one recording per instruction (transposed)")
        # Ambiguous: assume axis 0 = recordings, axis 1 = samples, split.
        return Alignment(segment_axis(traces, b),
                         f"2D {shape}: assumed (recordings, samples), split into {n_instr} windows")

    if traces.ndim == 1:
        return Alignment(segment_axis(traces[None, :], shape[0]),
                         f"1D {shape}: single recording split into {n_instr} windows")

    raise ValueError(f"unsupported traces shape {shape}")


def resample_segment(seg: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a ``(R, L)`` segment along its sample axis to ``n_points``."""
    seg = np.asarray(seg, dtype=np.float64)
    r, length = seg.shape
    if length == n_points:
        return seg
    x_old = np.linspace(0.0, 1.0, length)
    x_new = np.linspace(0.0, 1.0, n_points)
    out = np.empty((r, n_points), dtype=np.float64)
    for i in range(r):
        out[i] = np.interp(x_new, x_old, seg[i])
    return out


# ---------------------------------------------------------------------------
# Streaming leakage accumulator
# ---------------------------------------------------------------------------
class LeakageAccumulator:
    """Accumulates per-class moments to compute NICV / SNR / MI in one pass."""

    def __init__(self, n_points: int):
        self.n_points = n_points
        self.counts: Dict[str, int] = {}
        self.sums: Dict[str, np.ndarray] = {}
        self.sumsqs: Dict[str, np.ndarray] = {}

    def add(self, operator: str, recordings: np.ndarray) -> None:
        rec = np.asarray(recordings, dtype=np.float64)
        if rec.ndim == 1:
            rec = rec[None, :]
        if operator not in self.counts:
            self.counts[operator] = 0
            self.sums[operator] = np.zeros(self.n_points)
            self.sumsqs[operator] = np.zeros(self.n_points)
        self.counts[operator] += rec.shape[0]
        self.sums[operator] += rec.sum(axis=0)
        self.sumsqs[operator] += (rec * rec).sum(axis=0)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def _global_moments(self) -> Tuple[np.ndarray, np.ndarray, int]:
        n = self.total
        gsum = np.zeros(self.n_points)
        gsumsq = np.zeros(self.n_points)
        for op in self.counts:
            gsum += self.sums[op]
            gsumsq += self.sumsqs[op]
        return gsum, gsumsq, n

    def compute(self) -> dict:
        """Return the full leakage report as JSON-serialisable primitives."""
        eps = config.EPS
        ops = sorted(self.counts, key=lambda o: -self.counts[o])
        gsum, gsumsq, n = self._global_moments()
        if n == 0:
            raise ValueError("no instructions accumulated")

        gmean = gsum / n
        gvar = np.maximum(gsumsq / n - gmean * gmean, eps)

        # Between-class variance: sum_c S_c^2 / n_c / N - gmean^2.
        between = np.zeros(self.n_points)
        for op in ops:
            between += self.sums[op] ** 2 / self.counts[op]
        between = np.maximum(between / n - gmean * gmean, 0.0)

        nicv = np.clip(between / gvar, 0.0, 1.0)
        within = np.maximum(gvar - between, eps)
        snr = between / within
        # Gaussian mutual-information estimate (bits): -0.5 log2(1 - NICV).
        mi = -0.5 * np.log2(np.clip(1.0 - nicv, 1e-9, 1.0))

        # One-vs-rest NICV per operator (free from the same moments).
        per_op_curve: Dict[str, List[float]] = {}
        per_op_peak: Dict[str, float] = {}
        for op in ops:
            n_o = self.counts[op]
            s_o = self.sums[op]
            n_r = n - n_o
            s_r = gsum - s_o
            btw = s_o ** 2 / n_o
            if n_r > 0:
                btw = btw + s_r ** 2 / n_r
            btw = np.maximum(btw / n - gmean * gmean, 0.0)
            curve = np.clip(btw / gvar, 0.0, 1.0)
            per_op_curve[op] = curve.round(6).tolist()
            per_op_peak[op] = float(curve.max())

        mean_traces = {op: (self.sums[op] / self.counts[op]).round(6).tolist() for op in ops}

        peak_idx = int(np.argmax(nicv))
        attack = model_based_template_attack(self, ops, nicv, within, gmean)

        return {
            "n_points": self.n_points,
            "sample_axis": list(range(self.n_points)),
            "operators": ops,
            "operator_counts": {op: int(self.counts[op]) for op in ops},
            "total_instructions": int(n),
            "nicv": nicv.round(6).tolist(),
            "snr": snr.round(6).tolist(),
            "mi_bits": mi.round(6).tolist(),
            "global_mean": gmean.round(6).tolist(),
            "mean_traces": mean_traces,
            "per_operator_nicv_peak": {op: round(v, 6) for op, v in per_op_peak.items()},
            "per_operator_nicv_curve": per_op_curve,
            "peak_sample": peak_idx,
            "peak_nicv": float(nicv[peak_idx]),
            "template_attack": attack,
        }


def model_based_template_attack(
    acc: "LeakageAccumulator",
    ops: List[str],
    nicv: np.ndarray,
    within: np.ndarray,
    gmean: np.ndarray,
) -> dict:
    """Estimate operator-classification accuracy with a Gaussian template model.

    Rather than re-reading the whole dataset, we build one Gaussian template per
    operator from the accumulated moments (mean at the top-K most leaky samples,
    shared diagonal within-class variance) and Monte-Carlo the classification
    accuracy.  Equal draws per class => *balanced* accuracy, so an imbalanced
    operator mix cannot inflate the score.  The random baseline is ``1/C``.
    """
    ops = [op for op in ops if acc.counts[op] > 0]
    c = len(ops)
    if c < 2:
        return {"available": False, "reason": "need >= 2 operators"}

    k = min(config.TEMPLATE_TOP_K, acc.n_points)
    idx = np.argsort(nicv)[-k:]
    var = np.maximum(within[idx], config.EPS)
    means = np.stack([acc.sums[op][idx] / acc.counts[op] for op in ops])  # (C, K)

    rng = np.random.default_rng(0)
    m = config.TEMPLATE_MC
    confusion = np.zeros((c, c), dtype=np.int64)
    for ci in range(c):
        samples = means[ci] + rng.normal(size=(m, k)) * np.sqrt(var)
        # Nearest template in variance-normalised (whitened) space.
        d = ((samples[:, None, :] - means[None, :, :]) ** 2 / var).sum(axis=2)
        preds = d.argmin(axis=1)
        for p in preds:
            confusion[ci, p] += 1

    acc_balanced = float(np.trace(confusion) / confusion.sum())
    row_sums = confusion.sum(axis=1, keepdims=True)
    conf_norm = (confusion / np.maximum(row_sums, 1)).round(4).tolist()
    return {
        "available": True,
        "accuracy": round(acc_balanced, 4),
        "baseline": round(1.0 / c, 4),
        "labels": ops,
        "confusion": conf_norm,
        "top_k_samples": sorted(int(i) for i in idx),
        "note": "Balanced accuracy of a Gaussian template classifier (model-based, "
                "diagonal covariance) over the top-K most leaky samples.",
    }
