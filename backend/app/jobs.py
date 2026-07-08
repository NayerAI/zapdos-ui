"""Background processing of an uploaded zip into leakage results + a store.

One streaming pass over every npz:
  * NICV / SNR / MI are accumulated over the *entire* dataset;
  * a bounded, representative sample of per-instruction mean waveforms (and a
    few raw recordings) is retained via reservoir sampling for the interactive
    explorer and wavelet lab.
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


# ---------------------------------------------------------------------------
# Reservoir sampling store for the interactive explorer
# ---------------------------------------------------------------------------
class ReservoirStore:
    """Keeps a bounded, representative sample of per-instruction waveforms."""

    def __init__(self, n_points: int, mean_cap: int, recs_cap: int, recs_kept: int):
        self.n_points = n_points
        self.mean_cap = mean_cap
        self.recs_cap = recs_cap
        self.recs_kept = recs_kept
        self.rng = np.random.default_rng(1234)
        self.seen = 0
        self.means: List[np.ndarray] = []
        self.operators: List[str] = []
        self.instr_idx: List[int] = []
        self.file_idx: List[int] = []
        self.recs = {}            # slot -> (R, n_points)
        self.recs_count = 0

    def _wants_recs(self) -> bool:
        return self.recs_count < self.recs_cap

    def add(self, mean_vec, operator, instr_index, file_index, raw_recs=None):
        self.seen += 1
        slot = None
        if len(self.means) < self.mean_cap:
            slot = len(self.means)
            self.means.append(mean_vec)
            self.operators.append(operator)
            self.instr_idx.append(instr_index)
            self.file_idx.append(file_index)
        else:
            j = int(self.rng.integers(0, self.seen))
            if j < self.mean_cap:
                slot = j
                if slot in self.recs:          # evict old recs
                    del self.recs[slot]
                    self.recs_count -= 1
                self.means[slot] = mean_vec
                self.operators[slot] = operator
                self.instr_idx[slot] = instr_index
                self.file_idx[slot] = file_index
        if slot is not None and raw_recs is not None and self._wants_recs():
            self.recs[slot] = raw_recs[: self.recs_kept]
            self.recs_count += 1

    def finalize(self):
        m = len(self.means)
        store_mean = np.asarray(self.means, dtype=np.float32) if m else np.zeros((0, self.n_points), np.float32)
        rec_slots = sorted(self.recs)
        if rec_slots:
            recs_stack = np.stack([
                np.pad(self.recs[s], ((0, self.recs_kept - self.recs[s].shape[0]), (0, 0)))
                if self.recs[s].shape[0] < self.recs_kept else self.recs[s]
                for s in rec_slots
            ]).astype(np.float32)
        else:
            recs_stack = np.zeros((0, self.recs_kept, self.n_points), np.float32)
        manifest = {
            "operators": np.array(self.operators, dtype=object),
            "instr_index": np.array(self.instr_idx, dtype=np.int32),
            "file_index": np.array(self.file_idx, dtype=np.int32),
            "rec_slot": np.array(rec_slots, dtype=np.int32),
        }
        return store_mean, recs_stack, manifest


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
    store = ReservoirStore(n_points, config.STORE_MEAN_CAP, config.STORE_RECS_CAP,
                           config.RECORDINGS_KEPT)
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

        for i, seg in enumerate(aligned.segments):
            op = analysis.operator_of(lines[i])
            seg_rs = analysis.resample_segment(seg, n_points)   # (R, n_points)
            acc.add(op, seg_rs)
            mean_vec = seg_rs.mean(axis=0).astype(np.float32)
            store.add(mean_vec, op, i, file_index, raw_recs=seg_rs.astype(np.float32))

        processed += 1
        if fi % 25 == 0 or fi == total - 1:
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
        "store_mean_cap": config.STORE_MEAN_CAP,
        "store_recs_cap": config.STORE_RECS_CAP,
        "recordings_kept": config.RECORDINGS_KEPT,
    }

    storage.update_upload(upload_id, stage="saving", progress=0.94)
    store_mean, store_recs, manifest = store.finalize()
    manifest["file_names"] = np.array(file_names, dtype=object)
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
