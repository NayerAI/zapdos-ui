"""Query layer over the reduced per-instruction store for the UI.

Powers the waveform explorer ("show every waveform where instruction 10 is a
``sub``", grouped/compared by class) and feeds signals to the wavelet lab.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import storage

# Hard ceiling so a query can never try to ship a million lines to the browser.
OVERLAY_HARD_CAP = 1000


def get_meta(upload_id: str) -> Optional[dict]:
    manifest = storage.load_manifest(upload_id)
    mean = storage.load_store_mean(upload_id)
    if manifest is None or mean is None:
        return None
    ops = manifest["operators"].astype(str)
    instr = manifest["instr_index"].astype(int)
    files = manifest.get("file_names")
    unique_ops = sorted(set(ops.tolist()))
    op_counts = {op: int((ops == op).sum()) for op in unique_ops}
    return {
        "n_rows": int(mean.shape[0]),
        "n_points": int(mean.shape[1]),
        "operators": unique_ops,
        "operator_counts": op_counts,
        "instr_index_min": int(instr.min()) if instr.size else 0,
        "instr_index_max": int(instr.max()) if instr.size else 0,
        "n_files": int(len(files)) if files is not None else 0,
        "has_recordings": storage.load_store_recs(upload_id) is not None
                          and storage.load_store_recs(upload_id).shape[0] > 0,
    }


def _filter_indices(manifest: dict, filters: dict) -> np.ndarray:
    ops = manifest["operators"].astype(str)
    instr = manifest["instr_index"].astype(int)
    fidx = manifest["file_index"].astype(int)
    mask = np.ones(ops.shape[0], dtype=bool)

    sel_ops = filters.get("operators")
    if sel_ops:
        mask &= np.isin(ops, np.array([str(o) for o in sel_ops]))
    sel_instr = filters.get("instr_indices")
    if sel_instr:
        mask &= np.isin(instr, np.array([int(i) for i in sel_instr]))
    rng = filters.get("instr_range")
    if rng and len(rng) == 2 and rng[0] is not None and rng[1] is not None:
        mask &= (instr >= int(rng[0])) & (instr <= int(rng[1]))
    sel_files = filters.get("files")
    if sel_files:
        mask &= np.isin(fidx, np.array([int(f) for f in sel_files]))
    return np.nonzero(mask)[0]


def _group_key(manifest: dict, idx: np.ndarray, group_by: str) -> np.ndarray:
    if group_by == "operator":
        return manifest["operators"].astype(str)[idx]
    if group_by == "instr_index":
        return np.array([f"instr {i}" for i in manifest["instr_index"].astype(int)[idx]])
    if group_by == "file":
        names = manifest.get("file_names")
        fidx = manifest["file_index"].astype(int)[idx]
        if names is not None:
            names = names.astype(str)
            return np.array([names[i] if i < len(names) else str(i) for i in fidx])
        return np.array([f"file {i}" for i in fidx])
    return np.array(["all"] * len(idx))


def waveforms(upload_id: str, filters: dict, mode: str = "overlay",
              group_by: str = "operator", max_traces: int = 300,
              source: str = "mean") -> dict:
    manifest = storage.load_manifest(upload_id)
    if source == "recordings":
        store = storage.load_store_recs(upload_id)
        rec_slot = manifest["rec_slot"].astype(int) if manifest is not None else None
    else:
        store = storage.load_store_mean(upload_id)
    if manifest is None or store is None or store.shape[0] == 0:
        return {"available": False, "reason": "no store for this upload"}

    idx = _filter_indices(manifest, filters)

    # For the recordings source, restrict to rows that actually have raw recs.
    if source == "recordings":
        slot_of = {int(r): k for k, r in enumerate(rec_slot)}
        idx = np.array([i for i in idx if int(i) in slot_of], dtype=int)

    if idx.size == 0:
        return {"available": True, "mode": mode, "n_points": int(store.shape[-1]),
                "series": [], "total_matched": 0}

    groups = _group_key(manifest, idx, group_by)
    n_points = int(store.shape[-1])
    time = list(range(n_points))

    if mode == "aggregate":
        series = []
        for g in sorted(set(groups.tolist())):
            g_idx = idx[groups == g]
            if source == "recordings":
                rows = np.concatenate([store[slot_of[int(i)]] for i in g_idx], axis=0)
            else:
                rows = np.asarray(store[g_idx])
            mean = rows.mean(axis=0)
            lo = np.percentile(rows, 10, axis=0)
            hi = np.percentile(rows, 90, axis=0)
            series.append({
                "group": str(g), "n": int(rows.shape[0]),
                "mean": mean.round(6).tolist(),
                "lower": lo.round(6).tolist(),
                "upper": hi.round(6).tolist(),
            })
        return {"available": True, "mode": "aggregate", "time": time,
                "n_points": n_points, "series": series,
                "total_matched": int(idx.size), "group_by": group_by}

    # overlay
    cap = min(int(max_traces), OVERLAY_HARD_CAP)
    total = int(idx.size)
    if source == "recordings":
        total = sum(int(store[slot_of[int(i)]].shape[0]) for i in idx)
    rng = np.random.default_rng(7)
    series = []
    if source == "recordings":
        # flatten (instruction, recording) then subsample
        flat = []
        for i in idx:
            g = None
            for r in range(store[slot_of[int(i)]].shape[0]):
                flat.append((int(i), r))
        flat = np.array(flat)
        if len(flat) > cap:
            pick = rng.choice(len(flat), cap, replace=False)
            flat = flat[pick]
        for i, r in flat:
            gi = np.nonzero(idx == i)[0][0]
            series.append({"group": str(groups[gi]),
                           "label": f"row{i}·rec{r}",
                           "values": np.asarray(store[slot_of[int(i)]][r]).round(6).tolist()})
    else:
        sel = idx
        if idx.size > cap:
            pick = rng.choice(idx.size, cap, replace=False)
            sel = idx[pick]
            groups_sel = groups[pick]
        else:
            groups_sel = groups
        rows = np.asarray(store[sel])
        for k in range(len(sel)):
            series.append({"group": str(groups_sel[k]),
                           "label": f"row{int(sel[k])}",
                           "values": rows[k].round(6).tolist()})
    return {"available": True, "mode": "overlay", "time": time, "n_points": n_points,
            "series": series, "total_matched": total, "shown": len(series),
            "group_by": group_by}


def build_signal(upload_id: str, filters: dict, signal: str = "group_mean") -> Optional[np.ndarray]:
    """Return a single 1-D signal for the wavelet lab."""
    manifest = storage.load_manifest(upload_id)
    mean = storage.load_store_mean(upload_id)
    if manifest is None or mean is None or mean.shape[0] == 0:
        return None
    if isinstance(signal, int) or (isinstance(signal, str) and signal.isdigit()):
        row = int(signal)
        if 0 <= row < mean.shape[0]:
            return np.asarray(mean[row], dtype=np.float64)
        return None
    idx = _filter_indices(manifest, filters)
    if idx.size == 0:
        return None
    return np.asarray(mean[idx]).mean(axis=0).astype(np.float64)


def grouped_signals_by_operator(upload_id: str, filters: dict,
                                max_per_group: int = 60) -> Dict[str, np.ndarray]:
    manifest = storage.load_manifest(upload_id)
    mean = storage.load_store_mean(upload_id)
    if manifest is None or mean is None:
        return {}
    idx = _filter_indices(manifest, filters)
    ops = manifest["operators"].astype(str)[idx]
    rng = np.random.default_rng(11)
    out: Dict[str, np.ndarray] = {}
    for op in sorted(set(ops.tolist())):
        g_idx = idx[ops == op]
        if g_idx.size > max_per_group:
            g_idx = g_idx[rng.choice(g_idx.size, max_per_group, replace=False)]
        out[op] = np.asarray(mean[np.sort(g_idx)], dtype=np.float64)
    return out
