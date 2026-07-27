"""Persistence: a small SQLite database plus per-upload files on disk.

Layout under ``data/uploads/<id>/``::

    store_mean.npy    (M, n_points) float32   mean waveform per instruction
    store_recs.npy    (M2, R, n_points) float32   a few raw recordings (subset)
    manifest.npz      operator/instr_index/file_index arrays + rec_index map
    results.json      the NICV / SNR / MI / template-attack report
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np

from . import config

_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    config.ensure_dirs()
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS uploads (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                original_filename TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                progress REAL NOT NULL DEFAULT 0,
                stage TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                num_npz INTEGER,
                num_instructions INTEGER,
                num_operators INTEGER,
                peak_nicv REAL,
                summary_json TEXT
            );
            CREATE TABLE IF NOT EXISTS comments (
                id TEXT PRIMARY KEY,
                upload_id TEXT NOT NULL,
                author TEXT,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (upload_id) REFERENCES uploads(id) ON DELETE CASCADE
            );
            """
        )


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------
def upload_dir(upload_id: str) -> Path:
    return config.UPLOADS_DIR / upload_id


def create_upload(name: str, original_filename: str) -> str:
    uid = uuid.uuid4().hex[:12]
    now = _now()
    with _lock, db() as conn:
        conn.execute(
            "INSERT INTO uploads (id, name, original_filename, status, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?)",
            (uid, name, original_filename, "pending", now, now),
        )
    upload_dir(uid).mkdir(parents=True, exist_ok=True)
    return uid


def update_upload(upload_id: str, **fields) -> None:
    if not fields:
        return
    fields["updated_at"] = _now()
    cols = ", ".join(f"{k}=?" for k in fields)
    with _lock, db() as conn:
        conn.execute(f"UPDATE uploads SET {cols} WHERE id=?", (*fields.values(), upload_id))


def get_upload(upload_id: str) -> Optional[dict]:
    with db() as conn:
        row = conn.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()
    return dict(row) if row else None


def list_uploads() -> List[dict]:
    with db() as conn:
        rows = conn.execute("SELECT * FROM uploads ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def delete_upload(upload_id: str) -> bool:
    with _lock, db() as conn:
        cur = conn.execute("DELETE FROM uploads WHERE id=?", (upload_id,))
        conn.execute("DELETE FROM comments WHERE upload_id=?", (upload_id,))
        deleted = cur.rowcount > 0
    import shutil
    d = upload_dir(upload_id)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    return deleted


# ---------------------------------------------------------------------------
# Comments
# ---------------------------------------------------------------------------
def add_comment(upload_id: str, body: str, author: Optional[str]) -> dict:
    cid = uuid.uuid4().hex[:12]
    now = _now()
    with _lock, db() as conn:
        conn.execute(
            "INSERT INTO comments (id, upload_id, author, body, created_at) VALUES (?,?,?,?,?)",
            (cid, upload_id, author, body, now),
        )
    return {"id": cid, "upload_id": upload_id, "author": author, "body": body, "created_at": now}


def list_comments(upload_id: str) -> List[dict]:
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM comments WHERE upload_id=? ORDER BY created_at ASC", (upload_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def delete_comment(comment_id: str) -> bool:
    with _lock, db() as conn:
        cur = conn.execute("DELETE FROM comments WHERE id=?", (comment_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Results / store files
# ---------------------------------------------------------------------------
def results_path(upload_id: str) -> Path:
    return upload_dir(upload_id) / "results.json"


def save_results(upload_id: str, results: dict) -> None:
    with open(results_path(upload_id), "w") as f:
        json.dump(results, f)


def load_results(upload_id: str) -> Optional[dict]:
    p = results_path(upload_id)
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def save_store(upload_id: str, store_agg: np.ndarray, store_recs, manifest: dict) -> None:
    """Persist the per-file aggregator stacks ``(F, n_agg, L)``, raw sweep
    recordings ``(M, L)``, and the manifest."""
    d = upload_dir(upload_id)
    np.save(d / "store_agg.npy", store_agg.astype(np.float32))
    if store_recs is not None:
        np.save(d / "store_recs.npy", np.asarray(store_recs, dtype=np.float32))
    np.savez(d / "manifest.npz", **manifest)


def load_store_agg(upload_id: str) -> Optional[np.ndarray]:
    p = upload_dir(upload_id) / "store_agg.npy"
    return np.load(p, mmap_mode="r") if p.exists() else None


def load_store_recs(upload_id: str) -> Optional[np.ndarray]:
    p = upload_dir(upload_id) / "store_recs.npy"
    return np.load(p, mmap_mode="r") if p.exists() else None


def load_manifest(upload_id: str) -> Optional[dict]:
    p = upload_dir(upload_id) / "manifest.npz"
    if not p.exists():
        return None
    data = np.load(p, allow_pickle=True)
    return {k: data[k] for k in data.files}
