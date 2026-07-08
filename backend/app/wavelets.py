"""Wavelet transforms for the interactive wavelet lab.

Provides:
* a continuous wavelet transform (CWT) scalogram of a single signal,
* the difference of two scalograms (scalogram A - scalogram B), and
* a discrete wavelet transform (DWT) multilevel decomposition.
"""
from __future__ import annotations

import numpy as np
import pywt

# Continuous wavelets PyWavelets exposes for CWT.
CWT_WAVELETS = ["morl", "mexh", "gaus1", "gaus2", "cgau1", "cmor1.5-1.0", "shan1.5-1.0"]
# Discrete wavelets for DWT (db4 first so it is the default choice).
DWT_WAVELETS = ["db4", "db8", "sym4", "sym8", "coif2", "db2", "db1", "haar", "bior2.2"]


def _scales(num: int, n_points: int, min_scale=None, max_scale=None) -> np.ndarray:
    """A log-spaced scale vector spanning fine to coarse for ``n_points``."""
    num = int(np.clip(num, 8, 256))
    lo = float(min_scale) if min_scale else 1.0
    hi = float(max_scale) if max_scale else max(4.0, n_points / 4.0)
    lo = max(0.5, lo)
    hi = max(lo * 2, hi)
    return np.geomspace(lo, hi, num)


def _cwt_power(signal: np.ndarray, wavelet: str, num_scales: int,
               min_scale, max_scale, normalize: bool, logpower: bool):
    """Return (power, scales, freqs) for one signal — shared by scalogram/diff."""
    signal = np.asarray(signal, dtype=np.float64).ravel()
    scales = _scales(num_scales, signal.size, min_scale, max_scale)
    if wavelet not in CWT_WAVELETS:
        wavelet = "morl"
    sig = signal - signal.mean() if normalize else signal
    coeffs, freqs = pywt.cwt(sig, scales, wavelet)
    power = np.abs(coeffs)
    if logpower:
        power = np.log1p(power)
    return power, scales, np.asarray(freqs), signal, wavelet


def cwt_scalogram(signal: np.ndarray, wavelet: str = "morl", num_scales: int = 64,
                  min_scale=None, max_scale=None, normalize: bool = False,
                  logpower: bool = False) -> dict:
    """CWT scalogram (magnitude) of a 1-D ``signal`` with tunable scales."""
    power, scales, freqs, signal, wavelet = _cwt_power(
        signal, wavelet, num_scales, min_scale, max_scale, normalize, logpower)
    n = signal.size
    return {
        "wavelet": wavelet,
        "time": list(range(n)),
        "scales": scales.round(4).tolist(),
        "frequencies": freqs.round(6).tolist(),
        "power": power.round(6).tolist(),          # shape (num_scales, n)
        "signal": signal.round(6).tolist(),
        "peak_power": float(power.max()),
    }


def scalogram_difference(sig_a: np.ndarray, sig_b: np.ndarray, label_a: str, label_b: str,
                         wavelet: str = "morl", num_scales: int = 64,
                         min_scale=None, max_scale=None, normalize: bool = False,
                         logpower: bool = False) -> dict:
    """Difference of two scalograms: |CWT(A)| - |CWT(B)| over the shared plane."""
    pa, scales, freqs, sa, wavelet = _cwt_power(
        sig_a, wavelet, num_scales, min_scale, max_scale, normalize, logpower)
    pb, _, _, sb, _ = _cwt_power(
        sig_b, wavelet, num_scales, min_scale, max_scale, normalize, logpower)
    n = min(pa.shape[1], pb.shape[1])              # guard unequal lengths
    diff = pa[:, :n] - pb[:, :n]
    return {
        "wavelet": wavelet,
        "time": list(range(n)),
        "scales": scales.round(4).tolist(),
        "frequencies": freqs.round(6).tolist(),
        "diff": diff.round(6).tolist(),            # shape (num_scales, n), signed
        "peak_abs": float(np.abs(diff).max()),
        "label_a": label_a,
        "label_b": label_b,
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
