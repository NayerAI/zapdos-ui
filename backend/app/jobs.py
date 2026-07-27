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

from . import analysis, config, leakage, storage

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
# Full-resolution aggregator store for the interactive explorer / wavelet lab
# ---------------------------------------------------------------------------
class AggregatorStore:
    """Per file, keeps a stack of full-resolution *aggregated* traces (one per
    aggregator: mean/median/first/last/min/max/std) plus the file's parsed
    instructions and instruction sample boundaries.

    The aggregator is chosen at query time; storing the small fixed set makes
    switching instant and exact (computed over all recordings, once).
    """

    def __init__(self, aggregators: List[str]):
        self.aggs = aggregators
        self.L: Optional[int] = None
        self.rng = np.random.default_rng(1234)
        self.agg_stacks: List[np.ndarray] = []    # each (n_agg, L)
        self.file_ops: List[object] = []
        self.file_operands: List[object] = []
        self.bounds: List[np.ndarray] = []
        self.n_instr: List[int] = []
        self.native_len: List[int] = []
        self.file_names: List[str] = []
        self.seen = 0
        # raw single-shot recordings (reservoir) for the harmonic sweep, each
        # carrying its own file's parsed instructions so class labels are exact
        # regardless of the (separately reservoired) per-file explorer store.
        self.recs: List[np.ndarray] = []
        self.rec_ops: List[object] = []
        self.rec_operands: List[object] = []
        self.rec_seen = 0

    def _target_len(self, native: int) -> int:
        if self.L is None:
            self.L = int(min(native, config.EXPLORER_MAX_POINTS))
        return self.L

    def add_file(self, segments: List[np.ndarray], parsed, file_name: str):
        seg_lens = [s.shape[1] for s in segments]
        native = int(sum(seg_lens))
        L = self._target_len(native)

        stack = np.empty((len(self.aggs), L), dtype=np.float32)
        for ai, name in enumerate(self.aggs):
            full = np.concatenate([leakage.aggregate_segment(s, name) for s in segments])
            stack[ai] = _resample_1d(full, L).astype(np.float32)

        native_bounds = np.concatenate([[0], np.cumsum(seg_lens)]).astype(np.float64)
        bounds_L = np.round(native_bounds / max(native, 1) * L).astype(np.int32)
        bounds_L[-1] = L

        # Reservoir sampling over files so the store stays bounded.
        self.seen += 1
        slot = None
        if len(self.agg_stacks) < config.EXPLORER_FILES_CAP:
            slot = len(self.agg_stacks)
            self.agg_stacks.append(stack)
            self.file_ops.append(None); self.file_operands.append(None)
            self.bounds.append(None); self.n_instr.append(0)
            self.native_len.append(0); self.file_names.append(None)
        else:
            j = int(self.rng.integers(0, self.seen))
            if j < config.EXPLORER_FILES_CAP:
                slot = j
                self.agg_stacks[slot] = stack
        if slot is not None:
            self.file_ops[slot] = np.array([op for op, _ in parsed], dtype=object)
            self.file_operands[slot] = [list(operands) for _, operands in parsed]
            self.bounds[slot] = bounds_L
            self.n_instr[slot] = len(parsed)
            self.native_len[slot] = native
            self.file_names[slot] = file_name

        # Reservoir-sample a few raw full recordings (reconstructed from segments)
        # so the harmonic sweep has real single-shot traces; each carries its own
        # operators/operands for exact, reservoir-independent class labelling.
        ops_arr = np.array([op for op, _ in parsed], dtype=object)
        operands_list = [list(operands) for _, operands in parsed]
        n_rec = segments[0].shape[0]
        take = min(n_rec, config.SWEEP_RECS_PER_FILE)
        rows = (self.rng.choice(n_rec, take, replace=False) if n_rec > take else range(n_rec))
        for r in rows:
            self.rec_seen += 1
            full_r = np.concatenate([s[r] for s in segments])
            full_r = _resample_1d(full_r, L).astype(np.float32)
            if len(self.recs) < config.SWEEP_RECS_CAP:
                self.recs.append(full_r)
                self.rec_ops.append(ops_arr)
                self.rec_operands.append(operands_list)
            else:
                j = int(self.rng.integers(0, self.rec_seen))
                if j < config.SWEEP_RECS_CAP:
                    self.recs[j] = full_r
                    self.rec_ops[j] = ops_arr
                    self.rec_operands[j] = operands_list

    def finalize(self):
        L = self.L or 0
        na = len(self.aggs)
        stacks = (np.asarray(self.agg_stacks, dtype=np.float32)
                  if self.agg_stacks else np.zeros((0, na, L), np.float32))
        recs = (np.asarray(self.recs, dtype=np.float32)
                if self.recs else np.zeros((0, L), np.float32))

        def _obj_array(items):
            arr = np.empty(len(items), dtype=object)
            for i, v in enumerate(items):
                arr[i] = v
            return arr

        manifest = {
            "L": np.int32(L),
            "aggregators": np.array(self.aggs, dtype=object),
            "file_names": np.array(self.file_names, dtype=object),
            "file_ops": _obj_array(self.file_ops),
            "file_operands": _obj_array(self.file_operands),
            "bounds": _obj_array(self.bounds),
            "n_instr": np.array(self.n_instr, dtype=np.int32),
            "native_len": np.array(self.native_len, dtype=np.int32),
            "rec_ops": _obj_array(self.rec_ops),
            "rec_operands": _obj_array(self.rec_operands),
        }
        return stacks, recs, manifest

    def global_mean(self):
        """Average of the per-file mean-aggregator traces (for f_clk estimation)."""
        if not self.agg_stacks:
            return None
        mi = self.aggs.index("mean") if "mean" in self.aggs else 0
        return np.mean([s[mi] for s in self.agg_stacks], axis=0)


def file_moments(segments: List[np.ndarray], L: int):
    """Per-file (mean, meansq) full traces at resolution ``L`` and recording count."""
    seg_lens = [s.shape[1] for s in segments]
    native = int(sum(seg_lens))
    n = int(segments[0].shape[0])
    s_sum = np.concatenate([s.sum(axis=0) for s in segments])
    s_sq = np.concatenate([(s * s).sum(axis=0) for s in segments])
    mean_native = s_sum / n
    meansq_native = s_sq / n
    return _resample_1d(mean_native, L), _resample_1d(meansq_native, L), n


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

    store = AggregatorStore(leakage.AGGREGATORS)
    multi: Optional[leakage.MultiClassNICV] = None
    op_counter = {}
    file_names: List[str] = []
    first_layout = None
    skipped = 0
    processed = 0
    total_recordings = 0
    max_instr = 0
    fs = None                      # sample rate (from a metadata npz, if present)
    total = len(npz_files)

    storage.update_upload(upload_id, stage="analyzing", progress=0.05)

    for fi, path in enumerate(npz_files):
        try:
            with np.load(path, allow_pickle=True) as data:
                if "traces" not in data or "instructions" not in data:
                    # e.g. a metadata file: harvest the sample rate if it has one.
                    if fs is None and "samplerate" in data:
                        try:
                            fs = float(np.asarray(data["samplerate"]).ravel()[0])
                        except Exception:
                            pass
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
        try:
            aligned = analysis.align_traces_to_instructions(traces, len(lines))
        except Exception:
            skipped += 1
            continue

        if first_layout is None:
            first_layout = aligned.layout
        parsed = [analysis.parse_instruction(ln) for ln in lines]
        for op, _ in parsed:
            op_counter[op] = op_counter.get(op, 0) + 1
        max_instr = max(max_instr, len(parsed))

        file_names.append(path.name)
        # Explorer store: full-resolution aggregated traces + boundaries.
        store.add_file(aligned.segments, parsed, path.name)
        L = store.L
        if multi is None:
            multi = leakage.MultiClassNICV(L)
        # Full-trace NICV: one moment set per file, distributed to every class def.
        mean_L, meansq_L, n_rec = file_moments(aligned.segments, L)
        multi.add_file(mean_L, meansq_L, n_rec, parsed)
        total_recordings += n_rec

        processed += 1
        if fi % 10 == 0 or fi == total - 1:
            frac = 0.05 + 0.80 * (fi + 1) / total
            storage.update_upload(upload_id, progress=round(frac, 4),
                                  stage=f"analyzing {fi + 1}/{total}")

    if processed == 0 or multi is None:
        raise ValueError("no usable (traces, instructions) pairs found")

    storage.update_upload(upload_id, stage="computing metrics", progress=0.88)
    L = store.L
    class_defs = multi.compute()
    operators = sorted(op_counter, key=lambda o: -op_counter[o])
    peak_nicv = max((d["peak_nicv"] for d in class_defs), default=0.0)

    # Estimate the clock fundamental from the FFT of the global mean trace. When
    # no sample rate is known we work in cycles/sample (fs = 1).
    from . import sweep as _sweep
    gmean = store.global_mean()
    f_clk_est, fs_used = _sweep.estimate_fclk(gmean, fs)

    results = {
        "n_points": L,
        "layout": first_layout,
        "operators": operators,
        "operator_counts": {o: int(op_counter[o]) for o in operators},
        "num_npz": processed,
        "num_skipped": skipped,
        "num_recordings": total_recordings,
        "max_instr": max_instr,
        "file_names": file_names,
        "class_defs": class_defs,
        "default_class_def": class_defs[0]["id"] if class_defs else None,
        "peak_nicv": peak_nicv,
        "aggregators": leakage.AGGREGATORS,
        "fs": fs_used,
        "fs_known": fs is not None,
        "f_clk_est": f_clk_est,
        "params": {
            "explorer_resolution": int(L or 0),
            "explorer_files_cap": config.EXPLORER_FILES_CAP,
            "aggregators": leakage.AGGREGATORS,
        },
    }

    storage.update_upload(upload_id, stage="saving", progress=0.94)
    stacks, recs, manifest = store.finalize()
    storage.save_store(upload_id, stacks, recs, manifest)
    storage.save_results(upload_id, results)

    if not config.KEEP_EXTRACTED:
        shutil.rmtree(extracted, ignore_errors=True)
        zip_path.unlink(missing_ok=True)

    top = class_defs[0] if class_defs else {}
    summary = {
        "operators": operators,
        "peak_nicv": peak_nicv,
        "top_class_def": top.get("label"),
        "n_class_defs": len(class_defs),
        "n_points": L,
        "template_accuracy": top.get("template_attack", {}).get("accuracy"),
        "layout": first_layout,
    }
    import json
    storage.update_upload(
        upload_id,
        status="done",
        stage="done",
        progress=1.0,
        num_npz=processed,
        num_instructions=int(total_recordings),
        num_operators=len(operators),
        peak_nicv=peak_nicv,
        summary_json=json.dumps(summary),
        error=None,
    )
