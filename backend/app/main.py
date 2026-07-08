"""FastAPI application: upload, analysis results, explorer, wavelet lab, comments."""
from __future__ import annotations

import json
import shutil
from typing import List, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, explorer, jobs, storage, wavelets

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
    filters: dict = {}
    view: str = "full"             # full | instruction
    mode: str = "overlay"          # overlay | aggregate
    group_by: str = "file"         # file | operator | instr_index | none
    max_traces: int = 300
    source: str = "mean"           # mean | recordings


@app.post("/api/uploads/{upload_id}/waveforms")
def query_waveforms(upload_id: str, q: WaveformQuery):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")
    return explorer.waveforms(upload_id, q.filters, q.view, q.mode, q.group_by,
                              q.max_traces, q.source)


# ---------------------------------------------------------------------------
# Wavelet lab
# ---------------------------------------------------------------------------
class WaveletQuery(BaseModel):
    kind: str = "scalogram"        # scalogram | dwt | nicv
    wavelet: str = "morl"
    num_scales: int = 48
    level: Optional[int] = None
    filters: dict = {}
    view: str = "full"             # full | instruction (which signal to build)
    signal: str = "group_mean"
    max_signals_per_group: int = 60


@app.get("/api/wavelets/options")
def wavelet_options():
    return {"cwt": wavelets.CWT_WAVELETS, "dwt": wavelets.DWT_WAVELETS}


@app.post("/api/uploads/{upload_id}/wavelet")
def query_wavelet(upload_id: str, q: WaveletQuery):
    if not storage.get_upload(upload_id):
        raise HTTPException(404, "upload not found")

    if q.kind == "nicv":
        groups = explorer.grouped_signals_by_operator(upload_id, q.filters,
                                                       q.max_signals_per_group)
        if len(groups) < 2:
            raise HTTPException(400, "need >= 2 operator groups; loosen the filter")
        return wavelets.wavelet_domain_nicv(groups, q.wavelet, q.num_scales)

    sig = explorer.build_signal(upload_id, q.filters, q.view, q.signal)
    if sig is None:
        raise HTTPException(400, "no signal matched the filter")
    if q.kind == "dwt":
        return wavelets.dwt_levels(sig, q.wavelet, q.level)
    return wavelets.cwt_scalogram(sig, q.wavelet, q.num_scales)


# ---------------------------------------------------------------------------
# Frontend (served last so /api takes precedence)
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}


if config.FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")
