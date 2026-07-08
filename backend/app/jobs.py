"""Background processing of an uploaded zip into leakage results + a store.

One streaming pass over every npz:
  * NICV / SNR / MI are accumulated over the *entire* dataset (on resampled
    per-instruction windows);
  * a bounded, representative store of FULL-resolution traces (per-file means +
    a sample of individual recordings) together with instruction boundaries is
    retained for the interactive explorer and wavelet lab.
"""
from __future__ import annotations

import shutil
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import analysis, config, storage

_executor: Optional[ThreadPoolExecutor] = None


def get_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=config.WORKERS)
    return _executor


def submit(upload_id: str) -> None:
    get_executor().submit(_run_safe, upload_id)


def _run_safe(upload_id: str) -> None:
    try:
        process_upload(upload_id)
    except Exception as exc:  # noqa: BLE001
        storage.update_upload(
            upload_id, status="error", error=f"{exc}\n{traceback.format_exc()}", progress=0
        )


def _resample_1d(vec: np.ndarray, length: int) -> np.ndarray:
    """Resample a 1-D signal to ``length`` samples (identity if already equal)."""
    vec = np.asarray(vec, dtype=np.float64)
    if vec.size == length:
        return vec
    x_old = np.linspace(0.0, 1.0, vec.size)
    x_new = np.linspace(0.0, 1.0, length)
    return np.interp(x_new, x_old, vec)


# ---------------------------------------------------------------------------
# Full-resolution trace store for the interactive explorer
# ---------------------------------------------------------------------------
class FullTraceStore:
    """Keeps full-resolution traces (whole recording, all instructions) plus the
    per-file instruction operators and sample boundaries.

    * One mean trace per file (mean over all recordings), at display resolution.
    * A bounded reservoir of individual full recordings for the "raw" view.
    """

    def __init__(self):
        self.L: Optional[int] = None            # display resolution (set by 1st file)
        self.rng = np.random.default_rng(1234)
        # per-file
        self.means: List[np.ndarray] = []
        self.file_ops: List[np.ndarray] = []
        self.bounds: List[np.ndarray] = []
        self.n_instr: List[int] = []
        self.native_len: List[int] = []
        self.file_names: List[str] = []
        # individual-recording reservoir
        self.recs: List[np.ndarray] = []
        self.rec_file: List[int] = []
        self.rec_seen = 0

    def _target_len(self, native: int) -> int:
        if self.L is None:
            self.L = int(min(native, config.EXPLORER_MAX_POINTS))
        return self.L

    def add_file(self, segments: List[np.ndarray], operators: List[str],
                 file_index: int, file_name: str):
        """``segments``: list over instructions of (R, seg_len) arrays."""
        seg_lens = [s.shape[1] for s in segments]
        native = int(sum(seg_lens))
        L = self._target_len(native)

        # Per-file mean = concatenation of per-instruction means (cheap, exact).
        seg_means = [s.mean(axis=0) for s in segments]
        full_mean = np.concatenate(seg_means)
        # Instruction boundaries in native coordinates, then mapped to L.
        native_bounds = np.concatenate([[0], np.cumsum(seg_lens)]).astype(np.float64)
        bounds_L = np.round(native_bounds / max(native, 1) * L).astype(np.int32)
        bounds_L[-1] = L
        if len(self.means) < config.EXPLORER_FILES_CAP:
            self.means.append(_resample_1d(full_mean, L).astype(np.float32))
            self.file_ops.append(np.array(operators, dtype=object))
            self.bounds.append(bounds_L)
            self.n_instr.append(len(operators))
            self.native_len.append(native)
            self.file_names.append(file_name)

        # Reservoir over individual recordings (reconstruct a few full rows).
        n_rec = segments[0].shape[0]
        cand = min(n_rec, config.EXPLORER_RECS_PER_FILE)
        rows = self.rng.choice(n_rec, cand, replace=False) if n_rec > cand else range(n_rec)
        for r in rows:
            self.rec_seen += 1
            full_r = np.concatenate([s[r] for s in segments])
            full_r = _resample_1d(full_r, L).astype(np.float32)
            if len(self.recs) < config.EXPLORER_RECS_CAP:
                self.recs.append(full_r)
                self.rec_file.append(file_index)
            else:
                j = int(self.rng.integers(0, self.rec_seen))
                if j < config.EXPLORER_RECS_CAP:
                    self.recs[j] = full_r
                    self.rec_file[j] = file_index

    def finalize(self):
        L = self.L or 0
        means = np.asarray(self.means, dtype=np.float32) if self.means else np.zeros((0, L), np.float32)
        recs = np.asarray(self.recs, dtype=np.float32) if self.recs else np.zeros((0, L), np.float32)

        def _obj_array(items):
            arr = np.empty(len(items), dtype=object)
            for i, v in enumerate(items):
                arr[i] = v
            return arr

        manifest = {
            "L": np.int32(L),
            "file_names": np.array(self.file_names, dtype=object),
            "file_ops": _obj_array(self.file_ops),
            "bounds": _obj_array(self.bounds),
            "n_instr": np.array(self.n_instr, dtype=np.int32),
            "native_len": np.array(self.native_len, dtype=np.int32),
            "rec_file": np.array(self.rec_file, dtype=np.int32),
        }
        return means, recs, manifest


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def process_upload(upload_id: str) -> None:
    d = storage.upload_dir(upload_id)
    zip_path = d / "upload.zip"
    extracted = d / "extracted"

    storage.update_upload(upload_id, status="running", stage="extracting", progress=0.02)
    if extracted.exists():
        shutil.rmtree(extracted)
    extracted.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extracted)

    npz_files = sorted(p for p in extracted.rglob("*.npz"))
    if not npz_files:
        raise ValueError("no .npz files found in the uploaded zip")

    n_points = config.N_POINTS
    acc = analysis.LeakageAccumulator(n_points)
    store = FullTraceStore()
    file_names: List[str] = []
    first_layout = None
    skipped = 0
    processed = 0
    total = len(npz_files)

    storage.update_upload(upload_id, stage="analyzing", progress=0.05)

    for fi, path in enumerate(npz_files):
        try:
            with np.load(path, allow_pickle=True) as data:
                if "traces" not in data or "instructions" not in data:
                    skipped += 1
                    continue
                traces = data["traces"]
                instr_raw = data["instructions"]
        except Exception:
            skipped += 1
            continue

        lines = analysis.decode_instructions(instr_raw)
        if not lines:
            skipped += 1
            continue
        n_instr = len(lines)
        try:
            aligned = analysis.align_traces_to_instructions(traces, n_instr)
        except Exception:
            skipped += 1
            continue

        if first_layout is None:
            first_layout = aligned.layout

        file_index = len(file_names)
        file_names.append(path.name)
        operators = [analysis.operator_of(ln) for ln in lines]

        # NICV accumulation on resampled per-instruction windows.
        for i, seg in enumerate(aligned.segments):
            seg_rs = analysis.resample_segment(seg, n_points)   # (R, n_points)
            acc.add(operators[i], seg_rs)

        # Full-resolution explorer store (whole traces + instruction boundaries).
        store.add_file(aligned.segments, operators, file_index, path.name)

        processed += 1
        if fi % 10 == 0 or fi == total - 1:
            frac = 0.05 + 0.80 * (fi + 1) / total
            storage.update_upload(upload_id, progress=round(frac, 4),
                                  stage=f"analyzing {fi + 1}/{total}")

    if acc.total == 0:
        raise ValueError("no usable (traces, instructions) pairs found")

    storage.update_upload(upload_id, stage="computing metrics", progress=0.88)
    results = acc.compute()
    results["layout"] = first_layout
    results["num_npz"] = processed
    results["num_skipped"] = skipped
    results["file_names"] = file_names
    results["params"] = {
        "n_points": n_points,
        "explorer_resolution": int(store.L or 0),
        "explorer_files_cap": config.EXPLORER_FILES_CAP,
        "explorer_recs_cap": config.EXPLORER_RECS_CAP,
    }

    storage.update_upload(upload_id, stage="saving", progress=0.94)
    store_mean, store_recs, manifest = store.finalize()
    storage.save_store(upload_id, store_mean, store_recs, manifest)
    storage.save_results(upload_id, results)

    if not config.KEEP_EXTRACTED:
        shutil.rmtree(extracted, ignore_errors=True)
        zip_path.unlink(missing_ok=True)

    summary = {
        "operators": results["operators"],
        "operator_counts": results["operator_counts"],
        "peak_nicv": results["peak_nicv"],
        "peak_sample": results["peak_sample"],
        "n_points": n_points,
        "template_accuracy": results["template_attack"].get("accuracy"),
        "layout": first_layout,
    }
    import json
    storage.update_upload(
        upload_id,
        status="done",
        stage="done",
        progress=1.0,
        num_npz=processed,
        num_instructions=int(acc.total),
        num_operators=len(results["operators"]),
        peak_nicv=results["peak_nicv"],
        summary_json=json.dumps(summary),
        error=None,
    )
