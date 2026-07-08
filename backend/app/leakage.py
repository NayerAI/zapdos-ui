"""Full-trace NICV with *selectable classes*.

Instead of one fixed labelling, we consider many candidate class definitions and
compute a full-trace NICV curve for each:

* ``op@k``      — the operator of instruction ``k`` labels the whole trace;
* ``opnd{j}@k`` — the ``j``-th operand token of instruction ``k``.

For every file we accumulate one set of per-sample moments (over all its
recordings) and distribute them to every class definition (cheap: the moments
are identical, only the label differs).  Afterwards each definition with >= 2
classes yields a NICV/SNR/MI curve showing *where in the full trace* that field
leaks.  This directly answers "use the operator of instruction 10 as the class
and show me where it leaks".
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from . import analysis, config

MAX_SLOTS = 3          # operand slots considered per instruction
EMPTY = "∅"       # label for a missing operand (∅)


def _def_specs(parsed: List[Tuple[str, List[str]]]):
    """Yield ``(def_id, kind, instr_index, slot, label, class_value)`` for a file."""
    for k, (op, operands) in enumerate(parsed):
        yield (f"op@{k}", "operator", k, None, f"operator @ instr {k}", op)
        for j in range(MAX_SLOTS):
            tok = operands[j] if j < len(operands) else EMPTY
            yield (f"opnd{j}@{k}", "operand", k, j, f"operand {j + 1} @ instr {k}", tok)


class MultiClassNICV:
    """Accumulates full-trace moments and produces NICV per class definition."""

    def __init__(self, L: int):
        self.L = L
        # def_id -> {"kind","instr_index","slot","label","classes": {value: [n,S,Q]}}
        self.defs: Dict[str, dict] = {}

    def add_file(self, mean_L: np.ndarray, meansq_L: np.ndarray, n: int,
                 parsed: List[Tuple[str, List[str]]]) -> None:
        S = n * mean_L
        Q = n * meansq_L
        for def_id, kind, k, slot, label, value in _def_specs(parsed):
            d = self.defs.get(def_id)
            if d is None:
                d = {"kind": kind, "instr_index": k, "slot": slot,
                     "label": label, "classes": {}}
                self.defs[def_id] = d
            cls = d["classes"].get(value)
            if cls is None:
                d["classes"][value] = [n, S.copy(), Q.copy()]
            else:
                cls[0] += n
                cls[1] += S
                cls[2] += Q

    def compute(self, max_defs: int = 80, max_classes: int = 32) -> List[dict]:
        """Return per-definition leakage reports, most-leaky first."""
        reports = []
        for def_id, d in self.defs.items():
            classes = d["classes"]
            usable = {c: v for c, v in classes.items() if v[0] > 0}
            if len(usable) < 2 or len(usable) > max_classes:
                continue
            rep = analysis.class_metrics(usable, self.L)
            rep.update({
                "id": def_id,
                "kind": d["kind"],
                "instr_index": d["instr_index"],
                "slot": d["slot"],
                "label": d["label"],
            })
            # Drop the bulky global_mean/sample_axis from each def to keep JSON small.
            rep.pop("global_mean", None)
            rep.pop("sample_axis", None)
            reports.append(rep)
        reports.sort(key=lambda r: -r["peak_nicv"])
        return reports[:max_defs]


# ---------------------------------------------------------------------------
# Per-recording aggregators (how the X recordings of a file collapse to a trace)
# ---------------------------------------------------------------------------
AGGREGATORS = ["mean", "median", "first", "last", "min", "max", "std"]


def aggregate_segment(seg: np.ndarray, name: str) -> np.ndarray:
    """Collapse a ``(R, L)`` segment over its recordings axis by ``name``."""
    if name == "mean":
        return seg.mean(axis=0)
    if name == "median":
        return np.median(seg, axis=0)
    if name == "first":
        return seg[0]
    if name == "last":
        return seg[-1]
    if name == "min":
        return seg.min(axis=0)
    if name == "max":
        return seg.max(axis=0)
    if name == "std":
        return seg.std(axis=0)
    return seg.mean(axis=0)
