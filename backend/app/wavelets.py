"""Wavelet transforms for the interactive wavelet lab.

Provides:
* a continuous wavelet transform (CWT) scalogram of a single signal,
* a discrete wavelet transform (DWT) multilevel decomposition, and
* a *wavelet-domain NICV* — where in the time-frequency plane does the
  operator leak? — computed from a group of signals grouped by operator.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pywt

from . import config

# Continuous wavelets PyWavelets exposes for CWT.
CWT_WAVELETS = ["morl", "mexh", "gaus1", "gaus2", "cgau1", "cmor1.5-1.0", "shan1.5-1.0"]
# Discrete wavelets for DWT (db4 first so it is the default choice).
DWT_WAVELETS = ["db4", "db8", "sym4", "sym8", "coif2", "db2", "db1", "haar", "bior2.2"]


def _scales(num: int, n_points: int) -> np.ndarray:
    """A log-spaced scale vector spanning fine to coarse for ``n_points``."""
    num = int(np.clip(num, 8, 128))
    max_scale = max(4.0, n_points / 4.0)
    return np.geomspace(1.0, max_scale, num)


def cwt_scalogram(signal: np.ndarray, wavelet: str = "morl", num_scales: int = 48) -> dict:
    """CWT scalogram (magnitude) of a 1-D ``signal``."""
    signal = np.asarray(signal, dtype=np.float64).ravel()
    n = signal.size
    scales = _scales(num_scales, n)
    if wavelet not in CWT_WAVELETS:
        wavelet = "morl"
    coeffs, freqs = pywt.cwt(signal, scales, wavelet)
    power = np.abs(coeffs)
    return {
        "wavelet": wavelet,
        "time": list(range(n)),
        "scales": scales.round(4).tolist(),
        "frequencies": np.asarray(freqs).round(6).tolist(),
        "power": power.round(6).tolist(),          # shape (num_scales, n)
        "signal": signal.round(6).tolist(),
    }


def dwt_levels(signal: np.ndarray, wavelet: str = "db4", level: int | None = None) -> dict:
    """Multilevel DWT decomposition (approximation + detail coefficients)."""
    signal = np.asarray(signal, dtype=np.float64).ravel()
    if wavelet not in DWT_WAVELETS:
        wavelet = "db4"
    max_level = pywt.dwt_max_level(signal.size, pywt.Wavelet(wavelet).dec_len)
    max_level = max(1, max_level)
    if level is None or level > max_level or level < 1:
        level = max_level
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    approx = coeffs[0]
    details = coeffs[1:]
    return {
        "wavelet": wavelet,
        "level": level,
        "max_level": max_level,
        "signal": signal.round(6).tolist(),
        "approx": np.asarray(approx).round(6).tolist(),
        "details": [np.asarray(d).round(6).tolist() for d in details],
        "detail_labels": [f"D{level - i}" for i in range(len(details))],
    }


def wavelet_domain_nicv(
    groups: Dict[str, np.ndarray],
    wavelet: str = "morl",
    num_scales: int = 40,
) -> dict:
    """NICV over the CWT plane: leakage as a function of (scale, time).

    ``groups`` maps operator -> array of signals ``(n_i, n_points)``.  For every
    signal we take the CWT magnitude, then compute NICV of each (scale, time)
    coefficient across all signals grouped by operator.
    """
    ops = [op for op, arr in groups.items() if len(arr) > 0]
    if len(ops) < 2:
        return {"available": False, "reason": "need >= 2 operator groups with signals"}

    n_points = int(next(iter(groups.values())).shape[1])
    scales = _scales(num_scales, n_points)
    if wavelet not in CWT_WAVELETS:
        wavelet = "morl"

    shape = (len(scales), n_points)
    total_n = 0
    gsum = np.zeros(shape)
    gsumsq = np.zeros(shape)
    class_sum: Dict[str, np.ndarray] = {}
    class_cnt: Dict[str, int] = {}
    freqs_out = None

    for op in ops:
        arr = np.asarray(groups[op], dtype=np.float64)
        csum = np.zeros(shape)
        for sig in arr:
            coeffs, freqs = pywt.cwt(sig, scales, wavelet)
            freqs_out = freqs
            power = np.abs(coeffs)
            csum += power
            gsum += power
            gsumsq += power * power
        class_sum[op] = csum
        class_cnt[op] = len(arr)
        total_n += len(arr)

    gmean = gsum / total_n
    gvar = np.maximum(gsumsq / total_n - gmean * gmean, config.EPS)
    between = np.zeros(shape)
    for op in ops:
        between += class_sum[op] ** 2 / class_cnt[op]
    between = np.maximum(between / total_n - gmean * gmean, 0.0)
    nicv = np.clip(between / gvar, 0.0, 1.0)

    return {
        "available": True,
        "wavelet": wavelet,
        "time": list(range(n_points)),
        "scales": scales.round(4).tolist(),
        "frequencies": np.asarray(freqs_out).round(6).tolist(),
        "nicv": nicv.round(6).tolist(),            # (num_scales, n_points)
        "operators": ops,
        "counts": {op: class_cnt[op] for op in ops},
        "peak_nicv": float(nicv.max()),
    }
