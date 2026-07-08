"""Runtime configuration.

All tunables live here so the analysis behaviour is easy to reason about.
Values can be overridden with environment variables (``ZAPDOS_*``).
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
DATA_DIR = Path(os.environ.get("ZAPDOS_DATA_DIR", BASE_DIR / "data"))
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "zapdos.db"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

# ---------------------------------------------------------------------------
# Analysis parameters
# ---------------------------------------------------------------------------
# Every per-instruction trace segment is resampled (linear interpolation) to a
# common length so that segments coming from different npz files can be pooled
# into one NICV computation.  ``None`` => infer from the first file processed.
N_POINTS = _env_int("ZAPDOS_N_POINTS", 192)

# Cap the number of per-instruction mean waveforms retained for the interactive
# explorer.  NICV / SNR / MI are always computed over the *entire* dataset via a
# streaming accumulator; this cap only bounds the in-browser exploration store.
STORE_MEAN_CAP = _env_int("ZAPDOS_STORE_MEAN_CAP", 60_000)

# For a subset of instructions we also keep a handful of the raw (un-averaged)
# recordings so the explorer can show intra-instruction noise and the wavelet
# lab has real single-shot signals to play with.
STORE_RECS_CAP = _env_int("ZAPDOS_STORE_RECS_CAP", 20_000)
RECORDINGS_KEPT = _env_int("ZAPDOS_RECORDINGS_KEPT", 8)

# Template-attack (model based, Gaussian) settings.
TEMPLATE_TOP_K = _env_int("ZAPDOS_TEMPLATE_TOP_K", 32)      # leaky samples used
TEMPLATE_MC = _env_int("ZAPDOS_TEMPLATE_MC", 400)           # MC draws per class

# Keep the extracted npz files after building the store?  Off by default: the
# reduced store contains everything the UI needs and the raw npz can be large.
KEEP_EXTRACTED = os.environ.get("ZAPDOS_KEEP_EXTRACTED", "0") == "1"

# Number of background worker threads that process uploads.
WORKERS = _env_int("ZAPDOS_WORKERS", 2)

EPS = 1e-12


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
