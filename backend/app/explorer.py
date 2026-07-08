"""Query layer over the full-resolution trace store for the UI.

The store keeps, per npz file, the *whole* recording (all instructions, at
display resolution) plus that file's operators and per-instruction sample
boundaries.  This powers two explorer views:

* **full**        — plot entire recordings (all samples), compare files;
* **instruction** — extract a single instruction's window and compare operators
                    ("show every waveform where instruction 10 is a ``sub``").

It also feeds signals to the wavelet lab.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import numpy as np

from . import storage

OVERLAY_HARD_CAP = 1000


# ---------------------------------------------------------------------------
# store loading helpers
# ---------------------------------------------------------------------------
def _load(upload_id: str):
    manifest = storage.load_manifest(upload_id)
    means = storage.load_store_mean(upload_id)
    recs = storage.load_store_recs(upload_id)
    if manifest is None or means is None:
        return None
    return means, recs, manifest


def _file_ops(manifest, f) -> List[str]:
    return [str(x) for x in manifest["file_ops"][f]]


def _file_target(ops: List[str]) -> str:
    """A file's distinguishing operator(s): the non-modal ones (else the modal)."""
    if not ops:
        return "?"
    modal = Counter(ops).most_common(1)[0][0]
    rest = sorted(set(ops) - {modal})
    return ",".join(rest) if rest else modal


def get_meta(upload_id: str) -> Optional[dict]:
    loaded = _load(upload_id)
    if loaded is None:
        return None
    means, recs, manifest = loaded
    n_files = int(means.shape[0])
    op_counter: Counter = Counter()
    max_instr = 0
    for f in range(n_files):
        ops = _file_ops(manifest, f)
        op_counter.update(ops)
        max_instr = max(max_instr, len(ops))
    return {
        "n_files": n_files,
        "n_points": int(manifest["L"]),
        "operators": sorted(op_counter),
        "operator_counts": dict(op_counter),
        "instr_index_min": 0,
        "instr_index_max": max(0, max_instr - 1),
        "has_recordings": recs is not None and recs.shape[0] > 0,
        "file_names": [str(x) for x in manifest["file_names"]],
    }


# ---------------------------------------------------------------------------
# filtering
# ---------------------------------------------------------------------------
def _selected_files(manifest, means, filters) -> List[int]:
    n_files = int(means.shape[0])
    files = list(range(n_files))
    sel_files = filters.get("files")
    if sel_files:
        want = set(int(x) for x in sel_files)
        files = [f for f in files if f in want]
    ops = filters.get("operators")
    instr = filters.get("instr_indices")
    if ops or instr:
        ops_set = set(str(o) for o in ops) if ops else None
        keep = []
        for f in files:
            fops = _file_ops(manifest, f)
            idxs = [int(i) for i in instr] if instr else range(len(fops))
            hit = any(0 <= i < len(fops) and (ops_set is None or fops[i] in ops_set) for i in idxs)
            if hit:
                keep.append(f)
        files = keep
    return files


def _color_group(kind: str, manifest, f, i=None, op=None):
    if kind == "operator":
        return op if op is not None else _file_target(_file_ops(manifest, f))
    if kind == "instr_index":
        return f"instr {i}"
    if kind == "file":
        return str(manifest["file_names"][f])
    return "all"


# ---------------------------------------------------------------------------
# main waveform query
# ---------------------------------------------------------------------------
def waveforms(upload_id: str, filters: dict, view: str = "full",
              mode: str = "overlay", group_by: str = "file",
              max_traces: int = 300, source: str = "mean") -> dict:
    loaded = _load(upload_id)
    if loaded is None:
        return {"available": False, "reason": "no store for this upload"}
    means, recs, manifest = loaded
    L = int(manifest["L"])
    rec_file = manifest["rec_file"].astype(int) if recs is not None else np.zeros(0, int)
    files = _selected_files(manifest, means, filters)
    cap = min(int(max_traces), OVERLAY_HARD_CAP)
    rng = np.random.default_rng(7)

    if view == "instruction":
        return _instruction_view(manifest, means, recs, rec_file, files, filters,
                                 mode, group_by, cap, source, L, rng)
    return _full_view(manifest, means, recs, rec_file, files, filters,
                      mode, group_by, cap, source, L, rng)


def _highlight(manifest, files, filters, L):
    instr = filters.get("instr_indices")
    if instr and len(instr) == 1 and files:
        i = int(instr[0])
        b = manifest["bounds"][files[0]]
        if 0 <= i < len(b) - 1:
            return {"start": int(b[i]), "end": int(b[i + 1]), "label": f"instr {i}"}
    return None


def _full_view(manifest, means, recs, rec_file, files, filters, mode, group_by,
               cap, source, L, rng):
    time = list(range(L))
    highlight = _highlight(manifest, files, filters, L)

    if not files:
        return {"available": True, "view": "full", "mode": mode, "n_points": L,
                "time": time, "series": [], "total_matched": 0}

    if mode == "aggregate":
        # group whole traces, mean +/- band
        groups: Dict[str, List[int]] = {}
        for f in files:
            g = _color_group(group_by if group_by != "none" else "operator", manifest, f)
            groups.setdefault(g, []).append(f)
        series = []
        for g in sorted(groups):
            rows = np.asarray(means[groups[g]])
            series.append({"group": g, "n": int(rows.shape[0]),
                           "mean": rows.mean(0).round(6).tolist(),
                           "lower": np.percentile(rows, 10, 0).round(6).tolist(),
                           "upper": np.percentile(rows, 90, 0).round(6).tolist()})
        return {"available": True, "view": "full", "mode": "aggregate", "n_points": L,
                "time": time, "series": series, "total_matched": len(files),
                "group_by": group_by, "highlight": highlight}

    # overlay
    series = []
    if source == "recordings":
        rows = [r for r in range(len(rec_file)) if rec_file[r] in set(files)]
        total = len(rows)
        if total > cap:
            rows = [rows[k] for k in rng.choice(total, cap, replace=False)]
        for r in rows:
            f = int(rec_file[r])
            series.append({"group": _color_group(group_by, manifest, f),
                           "label": f"{manifest['file_names'][f]}·rec",
                           "values": np.asarray(recs[r]).round(6).tolist()})
        total_matched = total
    else:
        total_matched = len(files)
        show = files if len(files) <= cap else [files[k] for k in rng.choice(len(files), cap, replace=False)]
        for f in show:
            series.append({"group": _color_group(group_by, manifest, f),
                           "label": str(manifest["file_names"][f]),
                           "values": np.asarray(means[f]).round(6).tolist()})
    return {"available": True, "view": "full", "mode": "overlay", "n_points": L,
            "time": time, "series": series, "total_matched": total_matched,
            "shown": len(series), "group_by": group_by, "highlight": highlight}


def _members(manifest, files, filters):
    """List (file, instr_index, op, start, end) matching the filter."""
    ops = filters.get("operators")
    instr = filters.get("instr_indices")
    ops_set = set(str(o) for o in ops) if ops else None
    out = []
    for f in files:
        fops = _file_ops(manifest, f)
        b = manifest["bounds"][f]
        idxs = [int(i) for i in instr] if instr else range(len(fops))
        for i in idxs:
            if 0 <= i < len(fops) and (ops_set is None or fops[i] in ops_set):
                out.append((f, i, fops[i], int(b[i]), int(b[i + 1])))
    return out


def _instruction_view(manifest, means, recs, rec_file, files, filters, mode,
                      group_by, cap, source, L, rng):
    members = _members(manifest, files, filters)
    if not members:
        return {"available": True, "view": "instruction", "mode": mode, "n_points": L,
                "series": [], "total_matched": 0}

    if group_by == "none":
        group_by = "operator"

    if mode == "aggregate":
        groups: Dict[str, List[tuple]] = {}
        for m in members:
            g = _color_group(group_by, manifest, m[0], m[1], m[2])
            groups.setdefault(g, []).append(m)
        series = []
        for g in sorted(groups):
            ms = groups[g]
            lw = max(e - s for (_, _, _, s, e) in ms)
            start0 = int(np.median([s for (_, _, _, s, _) in ms]))
            stack = []
            for (f, i, op, s, e) in ms:
                w = np.asarray(means[f][s:e], dtype=np.float64)
                if w.size != lw:
                    w = np.interp(np.linspace(0, 1, lw), np.linspace(0, 1, max(w.size, 1)), w) if w.size else np.zeros(lw)
                stack.append(w)
            stack = np.asarray(stack)
            series.append({"group": g, "n": int(stack.shape[0]),
                           "x": list(range(start0, start0 + lw)),
                           "mean": stack.mean(0).round(6).tolist(),
                           "lower": np.percentile(stack, 10, 0).round(6).tolist(),
                           "upper": np.percentile(stack, 90, 0).round(6).tolist()})
        return {"available": True, "view": "instruction", "mode": "aggregate",
                "n_points": L, "series": series, "total_matched": len(members),
                "group_by": group_by}

    # overlay
    series = []
    if source == "recordings":
        rec_by_file: Dict[int, List[int]] = {}
        for r in range(len(rec_file)):
            rec_by_file.setdefault(int(rec_file[r]), []).append(r)
        pairs = []
        for (f, i, op, s, e) in members:
            for r in rec_by_file.get(f, []):
                pairs.append((f, i, op, s, e, r))
        total = len(pairs)
        if total > cap:
            pairs = [pairs[k] for k in rng.choice(total, cap, replace=False)]
        for (f, i, op, s, e, r) in pairs:
            series.append({"group": _color_group(group_by, manifest, f, i, op),
                           "label": f"{manifest['file_names'][f]}·i{i}·rec",
                           "x": list(range(s, e)),
                           "values": np.asarray(recs[r][s:e]).round(6).tolist()})
        total_matched = total
    else:
        total_matched = len(members)
        show = members if len(members) <= cap else [members[k] for k in rng.choice(len(members), cap, replace=False)]
        for (f, i, op, s, e) in show:
            series.append({"group": _color_group(group_by, manifest, f, i, op),
                           "label": f"{manifest['file_names'][f]}·i{i} ({op})",
                           "x": list(range(s, e)),
                           "values": np.asarray(means[f][s:e]).round(6).tolist()})
    return {"available": True, "view": "instruction", "mode": "overlay", "n_points": L,
            "series": series, "total_matched": total_matched, "shown": len(series),
            "group_by": group_by}


# ---------------------------------------------------------------------------
# signals for the wavelet lab
# ---------------------------------------------------------------------------
def build_signal(upload_id: str, filters: dict, view: str = "full",
                 signal: str = "group_mean") -> Optional[np.ndarray]:
    loaded = _load(upload_id)
    if loaded is None:
        return None
    means, recs, manifest = loaded
    files = _selected_files(manifest, means, filters)
    if not files:
        return None
    if view == "instruction":
        members = _members(manifest, files, filters)
        if not members:
            return None
        lw = max(e - s for (_, _, _, s, e) in members)
        stack = []
        for (f, i, op, s, e) in members:
            w = np.asarray(means[f][s:e], dtype=np.float64)
            if w.size != lw and w.size:
                w = np.interp(np.linspace(0, 1, lw), np.linspace(0, 1, w.size), w)
            stack.append(w)
        return np.asarray(stack).mean(0)
    return np.asarray(means[files]).mean(0).astype(np.float64)


def grouped_signals_by_operator(upload_id: str, filters: dict,
                                max_per_group: int = 60) -> Dict[str, np.ndarray]:
    """Instruction windows grouped by operator, resampled to a common length —
    the meaningful grouping for wavelet-domain operator leakage."""
    loaded = _load(upload_id)
    if loaded is None:
        return {}
    means, recs, manifest = loaded
    files = _selected_files(manifest, means, filters)
    members = _members(manifest, files, filters)
    if not members:
        return {}
    lw = max(e - s for (_, _, _, s, e) in members)
    lw = int(min(lw, 512))                       # keep CWT tractable
    by_op: Dict[str, List[np.ndarray]] = {}
    for (f, i, op, s, e) in members:
        w = np.asarray(means[f][s:e], dtype=np.float64)
        if w.size != lw and w.size:
            w = np.interp(np.linspace(0, 1, lw), np.linspace(0, 1, w.size), w)
        by_op.setdefault(op, []).append(w)
    rng = np.random.default_rng(11)
    out: Dict[str, np.ndarray] = {}
    for op, lst in by_op.items():
        arr = np.asarray(lst)
        if arr.shape[0] > max_per_group:
            arr = arr[rng.choice(arr.shape[0], max_per_group, replace=False)]
        out[op] = arr
    return out
