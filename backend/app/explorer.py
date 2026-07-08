"""Query layer over the per-file aggregator store.

Each file (instruction sequence) is stored as a small stack of full-resolution
*aggregated* traces (mean / median / first / last / min / max / std over its
recordings) plus its parsed instructions and instruction sample boundaries.

Supports:
* choosing the **aggregator** at query time;
* **filter clauses** on the instruction sequence — operator and/or operands at a
  given instruction index (add/remove/combine, ANDed together);
* listing matching traces (for the wavelet lab) and building a single signal for
  a chosen trace or the aggregate of a filtered set.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import numpy as np

from . import storage

OVERLAY_HARD_CAP = 1000


def _load(upload_id: str):
    manifest = storage.load_manifest(upload_id)
    stacks = storage.load_store_agg(upload_id)
    if manifest is None or stacks is None:
        return None
    return stacks, manifest


def _ops(manifest, f) -> List[str]:
    return [str(x) for x in manifest["file_ops"][f]]


def _operands(manifest, f) -> List[List[str]]:
    fo = manifest["file_operands"][f]
    return [list(x) for x in fo] if fo is not None else []


def _aggregators(manifest) -> List[str]:
    return [str(a) for a in manifest["aggregators"]]


def _agg_index(manifest, name: str) -> int:
    aggs = _aggregators(manifest)
    return aggs.index(name) if name in aggs else 0


def _file_target(ops: List[str]) -> str:
    if not ops:
        return "?"
    modal = Counter(ops).most_common(1)[0][0]
    rest = sorted(set(ops) - {modal})
    return ",".join(rest) if rest else modal


def get_meta(upload_id: str) -> Optional[dict]:
    loaded = _load(upload_id)
    if loaded is None:
        return None
    stacks, manifest = loaded
    n_files = int(stacks.shape[0])
    op_counter: Counter = Counter()
    max_instr = 0
    for f in range(n_files):
        ops = _ops(manifest, f)
        op_counter.update(ops)
        max_instr = max(max_instr, len(ops))
    return {
        "n_files": n_files,
        "n_points": int(manifest["L"]),
        "operators": sorted(op_counter),
        "operator_counts": dict(op_counter),
        "aggregators": _aggregators(manifest),
        "instr_index_min": 0,
        "instr_index_max": max(0, max_instr - 1),
        "file_names": [str(x) for x in manifest["file_names"]],
    }


# ---------------------------------------------------------------------------
# clause filtering
# ---------------------------------------------------------------------------
def _match_clause(manifest, f, clause) -> bool:
    k = clause.get("instr_index")
    if k is None:
        return True
    k = int(k)
    ops = _ops(manifest, f)
    if k < 0 or k >= len(ops):
        return False
    want_op = clause.get("operator")
    if want_op and ops[k] != str(want_op).lower():
        return False
    operands = clause.get("operands") or []
    if operands:
        fops = _operands(manifest, f)
        row = fops[k] if k < len(fops) else []
        for oc in operands:
            slot = int(oc.get("slot", 0))
            val = str(oc.get("value", "")).strip()
            if not val:
                continue
            if slot >= len(row) or row[slot].strip() != val:
                return False
    return True


def _match_files(manifest, n_files, clauses, combine: str = "and") -> List[int]:
    clauses = clauses or []
    if not clauses:
        return list(range(n_files))
    reduce = any if combine == "or" else all
    return [f for f in range(n_files)
            if reduce(_match_clause(manifest, f, c) for c in clauses)]


def _group_key(manifest, f, group_by, group_index) -> str:
    if group_by == "operator":
        ops = _ops(manifest, f)
        if group_index is not None and 0 <= int(group_index) < len(ops):
            return ops[int(group_index)]
        return _file_target(ops)
    if group_by == "file":
        return str(manifest["file_names"][f])
    return "all"


# ---------------------------------------------------------------------------
# waveform query
# ---------------------------------------------------------------------------
def waveforms(upload_id: str, clauses: list, aggregator: str = "mean",
              mode: str = "overlay", group_by: str = "file",
              group_index=None, max_traces: int = 300, combine: str = "and") -> dict:
    loaded = _load(upload_id)
    if loaded is None:
        return {"available": False, "reason": "no store for this upload"}
    stacks, manifest = loaded
    L = int(manifest["L"])
    ai = _agg_index(manifest, aggregator)
    n_files = int(stacks.shape[0])
    files = _match_files(manifest, n_files, clauses, combine)
    time = list(range(L))
    highlight = _highlight(manifest, files, clauses)
    cap = min(int(max_traces), OVERLAY_HARD_CAP)
    rng = np.random.default_rng(7)

    if not files:
        return {"available": True, "mode": mode, "n_points": L, "time": time,
                "series": [], "total_matched": 0, "aggregator": aggregator}

    if mode == "aggregate":
        groups: Dict[str, List[int]] = {}
        for f in files:
            g = _group_key(manifest, f, group_by if group_by != "none" else "operator", group_index)
            groups.setdefault(g, []).append(f)
        series = []
        for g in sorted(groups):
            rows = np.asarray(stacks[groups[g], ai, :])
            series.append({"group": g, "n": int(rows.shape[0]),
                           "mean": rows.mean(0).round(6).tolist(),
                           "lower": np.percentile(rows, 10, 0).round(6).tolist(),
                           "upper": np.percentile(rows, 90, 0).round(6).tolist()})
        return {"available": True, "mode": "aggregate", "n_points": L, "time": time,
                "series": series, "total_matched": len(files), "group_by": group_by,
                "highlight": highlight, "aggregator": aggregator}

    show = files if len(files) <= cap else [files[k] for k in rng.choice(len(files), cap, replace=False)]
    series = []
    for f in show:
        series.append({"group": _group_key(manifest, f, group_by, group_index),
                       "label": str(manifest["file_names"][f]),
                       "values": np.asarray(stacks[f, ai, :]).round(6).tolist()})
    return {"available": True, "mode": "overlay", "n_points": L, "time": time,
            "series": series, "total_matched": len(files), "shown": len(series),
            "group_by": group_by, "highlight": highlight, "aggregator": aggregator}


def _highlight(manifest, files, clauses):
    ks = [int(c["instr_index"]) for c in (clauses or [])
          if c.get("instr_index") is not None]
    if len(set(ks)) == 1 and files:
        k = ks[0]
        b = manifest["bounds"][files[0]]
        if b is not None and 0 <= k < len(b) - 1:
            return {"start": int(b[k]), "end": int(b[k + 1]), "label": f"instr {k}"}
    return None


# ---------------------------------------------------------------------------
# trace list + single signal (wavelet lab)
# ---------------------------------------------------------------------------
def list_traces(upload_id: str, clauses: list, combine: str = "and", max_items: int = 2000) -> dict:
    loaded = _load(upload_id)
    if loaded is None:
        return {"available": False, "reason": "no store"}
    stacks, manifest = loaded
    n_files = int(stacks.shape[0])
    files = _match_files(manifest, n_files, clauses, combine)
    items = []
    for f in files[:max_items]:
        ops = _ops(manifest, f)
        items.append({"index": int(f), "name": str(manifest["file_names"][f]),
                      "n_instr": len(ops), "summary": _file_target(ops)})
    return {"available": True, "total": len(files), "items": items,
            "aggregators": _aggregators(manifest), "n_points": int(manifest["L"])}


def signal_for_file(upload_id: str, file_index: int, aggregator: str = "mean") -> Optional[np.ndarray]:
    loaded = _load(upload_id)
    if loaded is None:
        return None
    stacks, manifest = loaded
    if not (0 <= file_index < stacks.shape[0]):
        return None
    ai = _agg_index(manifest, aggregator)
    return np.asarray(stacks[file_index, ai, :], dtype=np.float64)


def signal_for_filter(upload_id: str, clauses: list, aggregator: str = "mean",
                      combine: str = "and") -> Optional[np.ndarray]:
    loaded = _load(upload_id)
    if loaded is None:
        return None
    stacks, manifest = loaded
    n_files = int(stacks.shape[0])
    files = _match_files(manifest, n_files, clauses, combine)
    if not files:
        return None
    ai = _agg_index(manifest, aggregator)
    return np.asarray(stacks[files, ai, :]).mean(0).astype(np.float64)
