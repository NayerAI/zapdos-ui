"""End-to-end test: full-resolution explorer store on a whole-sequence layout.

Reproduces the real-data case — traces shaped (R, n_instr*S) recording a whole
20-instruction sequence — and checks that the explorer returns full-length
traces (not a single ~S-sample instruction window).
"""
import io
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def _make_zip(path, n_files=4, n_instr=20, seg=175, recordings=30):
    ops_per_file = [["nop"] * n_instr for _ in range(n_files)]
    # position 10 varies: nop / mov / adcs / sbcs
    variants = ["nop", "mov", "adcs", "sbcs"]
    with zipfile.ZipFile(path, "w") as zf:
        for f in range(n_files):
            ops_per_file[f][10] = variants[f % len(variants)]
            lines = [o if o == "nop" else f"{o} r6, r3" for o in ops_per_file[f]]
            text = "\n".join(lines)
            rng = np.random.default_rng(f)
            total = n_instr * seg
            traces = rng.standard_normal((recordings, total)).astype(np.float32)
            buf = io.BytesIO()
            np.savez_compressed(buf, traces=traces, instructions=np.array(text))
            zf.writestr(f"ds/trace_{f}.npz", buf.getvalue())


def test_full_resolution_explorer(tmp_path=None):
    tmp = Path(tempfile.mkdtemp())
    os.environ["ZAPDOS_DATA_DIR"] = str(tmp)
    # import AFTER setting the data dir so config picks it up
    import importlib
    from backend.app import config as _cfg
    importlib.reload(_cfg)
    from backend.app import storage, jobs, explorer
    importlib.reload(storage); importlib.reload(jobs); importlib.reload(explorer)

    n_instr, seg = 20, 175
    zpath = tmp / "in.zip"
    _make_zip(zpath, n_files=4, n_instr=n_instr, seg=seg)

    storage.init_db()
    uid = storage.create_upload("t", "in.zip")
    shutil.copy(zpath, storage.upload_dir(uid) / "upload.zip")
    jobs.process_upload(uid)

    meta = explorer.get_meta(uid)
    assert meta["n_points"] == n_instr * seg          # full trace, not a window
    assert meta["instr_index_max"] == n_instr - 1
    assert set(meta["operators"]) == {"nop", "mov", "adcs", "sbcs"}

    # full view returns full-length traces
    full = explorer.waveforms(uid, {}, view="full", mode="overlay", group_by="file")
    assert full["n_points"] == n_instr * seg
    assert len(full["series"][0]["values"]) == n_instr * seg

    # instruction view for index 10 places the window at its real position
    instr = explorer.waveforms(uid, {"instr_indices": [10]}, view="instruction",
                               mode="overlay", group_by="operator")
    xs = instr["series"][0]["x"]
    assert xs[0] == 10 * seg and len(xs) == seg
    groups = {s["group"] for s in instr["series"]}
    assert groups == {"nop", "mov", "adcs", "sbcs"}

    shutil.rmtree(tmp, ignore_errors=True)
    os.environ.pop("ZAPDOS_DATA_DIR", None)
    print("ok test_full_resolution_explorer")


if __name__ == "__main__":
    test_full_resolution_explorer()
    print("all explorer tests passed")
