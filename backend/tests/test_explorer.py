"""End-to-end test: aggregator store, clause filtering, and selectable NICV class.

Reproduces the real-data case — traces shaped (R, n_instr*S) recording a whole
20-instruction sequence where instruction 10 varies (nop/mov/adcs/sbcs) — and
checks aggregators, operator/operand filters, full-length signals, and that the
"operator @ instr 10" class definition is the top leakage class.
"""
import io
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def _make_zip(path, n_files=4, n_instr=20, seg=175, recordings=40):
    variants = [("nop", []), ("mov", ["r6", "r3"]), ("adcs", ["r6", "r3"]), ("sbcs", ["r6", "r3"])]
    with zipfile.ZipFile(path, "w") as zf:
        for f in range(n_files):
            op, operands = variants[f % len(variants)]
            lines = ["nop"] * n_instr
            lines[10] = op if not operands else f"{op} {operands[0]}, {operands[1]}"
            text = "\n".join(lines)
            rng = np.random.default_rng(f)
            traces = rng.standard_normal((recordings, n_instr * seg)).astype(np.float32)
            # inject an operator-dependent bump into instruction 10's window
            bump = (f + 1) * 2.0
            traces[:, 10 * seg:11 * seg] += bump
            buf = io.BytesIO()
            np.savez_compressed(buf, traces=traces, instructions=np.array(text))
            zf.writestr(f"ds/trace_{f}.npz", buf.getvalue())


def test_aggregator_store_and_class_defs():
    tmp = Path(tempfile.mkdtemp())
    os.environ["ZAPDOS_DATA_DIR"] = str(tmp)
    import importlib
    from backend.app import config as _cfg
    importlib.reload(_cfg)
    from backend.app import storage, leakage, jobs, explorer
    for m in (storage, leakage, jobs, explorer):
        importlib.reload(m)

    n_instr, seg = 20, 175
    zpath = tmp / "in.zip"
    _make_zip(zpath, n_files=4, n_instr=n_instr, seg=seg)

    storage.init_db()
    uid = storage.create_upload("t", "in.zip")
    shutil.copy(zpath, storage.upload_dir(uid) / "upload.zip")
    jobs.process_upload(uid)

    res = storage.load_results(uid)
    assert res["n_points"] == n_instr * seg                    # full trace
    assert res["default_class_def"] == "op@10"                 # instr 10 leaks most
    top = res["class_defs"][0]
    assert set(top["classes"]) == {"nop", "mov", "adcs", "sbcs"}
    assert top["peak_nicv"] > 0.5                              # strong injected leak
    assert 10 * seg <= top["peak_sample"] < 11 * seg          # peak in instr-10 window

    meta = explorer.get_meta(uid)
    assert set(meta["aggregators"]) == set(leakage.AGGREGATORS)

    # aggregator selection returns full-length traces, one per file
    for agg in ("mean", "median", "first"):
        w = explorer.waveforms(uid, [], aggregator=agg, mode="overlay", group_by="file")
        assert len(w["series"]) == 4
        assert len(w["series"][0]["values"]) == n_instr * seg

    # operator + operand clause
    cl = [{"instr_index": 10, "operator": "mov", "operands": [{"slot": 1, "value": "r3"}]}]
    w = explorer.waveforms(uid, cl, aggregator="mean")
    assert w["total_matched"] == 1

    # trace listing + per-file signal
    lt = explorer.list_traces(uid, [{"instr_index": 10, "operator": "adcs"}])
    assert lt["total"] == 1
    sig = explorer.signal_for_file(uid, lt["items"][0]["index"], "mean")
    assert sig is not None and sig.size == n_instr * seg

    shutil.rmtree(tmp, ignore_errors=True)
    os.environ.pop("ZAPDOS_DATA_DIR", None)
    print("ok test_aggregator_store_and_class_defs")


if __name__ == "__main__":
    test_aggregator_store_and_class_defs()
    print("all explorer tests passed")
