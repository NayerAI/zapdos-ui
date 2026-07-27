"""FastAPI application: upload, analysis results, explorer, wavelet lab, comments."""
from __future__ import annotations

import json
import shutil
from typing import List, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, explorer, jobs, storage, sweep, wavelets

app = FastAPI(title="Zapdos — Instruction Leakage Analysis", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    config.ensure_dirs()
    storage.init_db()


# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------
@app.post("/api/uploads")
async def create_upload(file: UploadFile = File(...), name: Optional[str] = Form(None)):
    if not file.filename:
        raise HTTPException(400, "no file provided")
    display = name or file.filename
    uid = storage.create_upload(display, file.filename)
    zip_path = storage.upload_dir(uid) / "upload.zip"
    with open(zip_path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    jobs.submit(uid)
    return {"id": uid, "name": display, "status": "pending"}


@app.get("/api/uploads")
def list_uploads():
    out = []
    for u in storage.list_uploads():
        if u.get("summary_json"):
            try:
                u["summary"] = json.loads(u["summary_json"])
            except json.JSONDecodeError:
                u["summary"] = None
        u.pop("summary_json", None)
        u["comment_count"] = len(storage.list_comments(u["id"]))
        out.append(u)
    return out


@app.get("/api/uploads/{upload_id}")
def get_upload(upload_id: str):
    u = storage.get_upload(upload_id)
    if not u:
        raise HTTPException(404, "upload not found")
    if u.get("summary_json"):
        try:
            u["summary"] = json.loads(u["summary_json"])
        except json.JSONDecodeError:
            u["summary"] = None
    u.pop("summary_json", None)
    return u


@app.delete("/api/uploads/{upload_id}")
def delete_upload(upload_id: str):
    if not storage.delete_upload(upload_id):
        raise HTTPException(404, "upload not found")
    return {"deleted": upload_id}


@app.get("/api/uploads/{upload_id}/results")
def get_results(upload_id: str):
    res = storage.load_results(upload_id)
    if res is None:
        u = storage.get_upload(upload_id)
        if not u:
            raise HTTPException(404, "upload not found")
        raise HTTPException(409, f"results not ready (status={u['status']})")
    return res


# ---------------------------------------------------------------------------
# Comments
# ---------------------------------------------------------------------------
class CommentIn(BaseModel):
    body: str
    author: Optional[str] = None


@app.get("/api/uploads/{upload_id}/comments")
def get_comments(upload_id: str):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")
    return storage.list_comments(upload_id)


@app.post("/api/uploads/{upload_id}/comments")
def post_comment(upload_id: str, comment: CommentIn):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")
    if not comment.body.strip():
        raise HTTPException(400, "comment body is empty")
    return storage.add_comment(upload_id, comment.body.strip(), comment.author)


@app.delete("/api/comments/{comment_id}")
def remove_comment(comment_id: str):
    if not storage.delete_comment(comment_id):
        raise HTTPException(404, "comment not found")
    return {"deleted": comment_id}


# ---------------------------------------------------------------------------
# Explorer
# ---------------------------------------------------------------------------
@app.get("/api/uploads/{upload_id}/explorer/meta")
def explorer_meta(upload_id: str):
    meta = explorer.get_meta(upload_id)
    if meta is None:
        raise HTTPException(409, "explorer store not ready")
    return meta


class WaveformQuery(BaseModel):
    clauses: list = []             # [{instr_index, operator?, operands:[{slot,value}]}]
    combine: str = "and"           # and | or
    aggregator: str = "mean"
    mode: str = "overlay"          # overlay | aggregate
    group_by: str = "file"         # file | operator | none
    group_index: Optional[int] = None
    max_traces: int = 300


@app.post("/api/uploads/{upload_id}/waveforms")
def query_waveforms(upload_id: str, q: WaveformQuery):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")
    return explorer.waveforms(upload_id, q.clauses, q.aggregator, q.mode,
                              q.group_by, q.group_index, q.max_traces, q.combine)


class TraceListQuery(BaseModel):
    clauses: list = []
    combine: str = "and"


@app.post("/api/uploads/{upload_id}/traces")
def query_traces(upload_id: str, q: TraceListQuery):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")
    return explorer.list_traces(upload_id, q.clauses, q.combine)


# ---------------------------------------------------------------------------
# Wavelet lab
# ---------------------------------------------------------------------------
class WaveletQuery(BaseModel):
    kind: str = "scalogram"        # scalogram | dwt
    wavelet: str = "morl"
    num_scales: int = 64
    min_scale: Optional[float] = None
    max_scale: Optional[float] = None
    normalize: bool = False
    logpower: bool = False
    level: Optional[int] = None
    aggregator: str = "mean"
    combine: str = "and"
    file_index: Optional[int] = None    # a specific trace...
    clauses: list = []                  # ...or the aggregate of a filtered set


class WaveletDiffQuery(BaseModel):
    file_a: int
    file_b: int
    aggregator: str = "mean"
    wavelet: str = "morl"
    num_scales: int = 64
    min_scale: Optional[float] = None
    max_scale: Optional[float] = None
    normalize: bool = False
    logpower: bool = False
    label_a: str = "A"
    label_b: str = "B"


@app.get("/api/wavelets/options")
def wavelet_options():
    return {"cwt": wavelets.CWT_WAVELETS, "dwt": wavelets.DWT_WAVELETS}


@app.post("/api/uploads/{upload_id}/wavelet")
def query_wavelet(upload_id: str, q: WaveletQuery):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")

    if q.file_index is not None:
        sig = explorer.signal_for_file(upload_id, q.file_index, q.aggregator)
    else:
        sig = explorer.signal_for_filter(upload_id, q.clauses, q.aggregator, q.combine)
    if sig is None:
        raise HTTPException(400, "no signal matched the selection")

    if q.kind == "dwt":
        return wavelets.dwt_levels(sig, q.wavelet, q.level)
    return wavelets.cwt_scalogram(sig, q.wavelet, q.num_scales, q.min_scale,
                                  q.max_scale, q.normalize, q.logpower)


@app.post("/api/uploads/{upload_id}/wavelet/diff")
def query_wavelet_diff(upload_id: str, q: WaveletDiffQuery):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")
    sa = explorer.signal_for_file(upload_id, q.file_a, q.aggregator)
    sb = explorer.signal_for_file(upload_id, q.file_b, q.aggregator)
    if sa is None or sb is None:
        raise HTTPException(400, "one of the traces was not found")
    return wavelets.scalogram_difference(sa, sb, q.label_a, q.label_b, q.wavelet,
                                         q.num_scales, q.min_scale, q.max_scale,
                                         q.normalize, q.logpower)


# ---------------------------------------------------------------------------
# Harmonic sweep
# ---------------------------------------------------------------------------
@app.get("/api/uploads/{upload_id}/sweep/meta")
def sweep_meta(upload_id: str):
    res = storage.load_results(upload_id)
    if res is None:
        raise HTTPException(409, "results not ready")
    defs = [{"id": d["id"], "label": d["label"], "n_classes": d["n_classes"],
             "peak_nicv": d["peak_nicv"]} for d in res.get("class_defs", [])]
    return {
        "fs": res.get("fs", 1.0),
        "fs_known": res.get("fs_known", False),
        "f_clk_est": res.get("f_clk_est"),
        "n_points": res.get("n_points"),
        "class_defs": defs,
        "default_class_def": res.get("default_class_def"),
        "has_recordings": storage.load_store_recs(upload_id) is not None,
    }


class SweepQuery(BaseModel):
    class_def: str
    fs: Optional[float] = None
    f_clk: float
    k_min: int = 1
    k_max: int = 12
    q_values: List[float] = [1, 2, 3, 4, 6, 8]
    c: float = 1.0


@app.post("/api/uploads/{upload_id}/sweep")
def run_sweep(upload_id: str, q: SweepQuery):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")
    if not q.f_clk or q.f_clk <= 0:
        raise HTTPException(400, "f_clk must be positive")
    recs, labels = explorer.recordings_for_class_def(upload_id, q.class_def, config.SWEEP_MAX_RECS)
    if recs is None:
        raise HTTPException(400, "no raw recordings for this class definition")
    k_lo = max(1, int(q.k_min))
    k_hi = min(int(q.k_max), k_lo + 31)                 # cap sweep width
    k_list = list(range(k_lo, k_hi + 1))
    q_list = [float(x) for x in q.q_values][:12] or [1.0]
    fs = q.fs if q.fs and q.fs > 0 else 1.0
    return sweep.harmonic_sweep(recs, labels, fs, q.f_clk, k_list, q_list, q.c)


# ---------------------------------------------------------------------------
# Frontend (served last so /api takes precedence)
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}


class RevalidatingStatic(StaticFiles):
    """Serve the SPA assets with ``Cache-Control: no-cache`` so browsers always
    revalidate (cheap 304 via ETag) and never run a stale ``app.js``/``styles.css``
    after an update — the usual cause of "I updated but nothing changed"."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


if config.FRONTEND_DIR.exists():
    app.mount("/", RevalidatingStatic(directory=str(config.FRONTEND_DIR), html=True), name="frontend")
