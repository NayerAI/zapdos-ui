"""Clock-harmonic × quality-factor (Q) leakage sweep.

A power trace is a clock carrier at ``f_clk`` plus harmonics, amplitude-modulated
by switching activity, so the data-dependent signal appears as AM on every
harmonic simultaneously — each a copy of the same message with a different SNR.
This module answers: **which harmonic leaks most, and how selectively can you
listen (Q) while still resolving individual clock cycles?**

For each candidate harmonic ``k`` and quality factor ``Q`` we demodulate every
recording with a complex-Morlet (``cmorB-C``) wavelet tuned to ``k·f_clk`` —
which is exactly a band-pass + Hilbert envelope — and measure the NICV of that
envelope across the chosen class.  The classic feasibility rule ``Q ≲ k`` (a
filter rings for ~Q carrier cycles, so higher harmonics afford more selectivity)
is returned as a boundary to overlay.

cmorB-C is ``ψ(t) ∝ exp(2πiC t)·exp(-t²/B)``; its centre frequency is ≈ ``C`` and
its quality factor ``Q ≈ 1.9·C·√B``, so ``B = (Q/(1.9·C))²`` and the scale for a
target frequency ``f`` is ``a = C·fs/f``.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pywt

from . import config

EPS = 1e-12


def estimate_fclk(mean_trace, fs: Optional[float]) -> Tuple[Optional[float], float]:
    """Estimate the clock fundamental from the FFT of the mean trace.

    Returns ``(f_clk, fs_used)``.  When ``fs`` is unknown we work in
    cycles/sample (``fs = 1``) so the sweep is still meaningful.
    """
    fs_used = float(fs) if fs and fs > 0 else 1.0
    if mean_trace is None:
        return None, fs_used
    x = np.asarray(mean_trace, dtype=np.float64)
    x = x - x.mean()
    n = x.size
    if n < 16:
        return None, fs_used
    spec = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_used)
    # Ignore the lowest 0.2% (drift/DC) and the top 2% (edge); pick the peak.
    lo = max(1, int(0.002 * spec.size))
    hi = max(lo + 1, int(0.98 * spec.size))
    band = spec[lo:hi]
    if band.size == 0:
        return None, fs_used
    f_clk = float(freqs[lo + int(np.argmax(band))])
    return (f_clk if f_clk > 0 else None), fs_used


def b_from_q(q: float, c: float) -> float:
    return max(1e-3, (q / (1.9 * c)) ** 2)


def cmor_name(q: float, c: float) -> str:
    return f"cmor{b_from_q(q, c):.4f}-{c:.4f}"


def _nicv_peak(classes: dict, L: int) -> Tuple[float, int]:
    """Peak NICV over time from per-class ``[n, S, Q]`` envelope moments."""
    labels = [c for c in classes if classes[c][0] > 0]
    if len(labels) < 2:
        return 0.0, 0
    n = sum(classes[c][0] for c in labels)
    gsum = np.zeros(L); gsumsq = np.zeros(L)
    for c in labels:
        gsum += classes[c][1]; gsumsq += classes[c][2]
    gmean = gsum / n
    gvar = np.maximum(gsumsq / n - gmean * gmean, EPS)
    between = np.zeros(L)
    for c in labels:
        between += classes[c][1] ** 2 / classes[c][0]
    between = np.maximum(between / n - gmean * gmean, 0.0)
    nicv = np.clip(between / gvar, 0.0, 1.0)
    idx = int(np.argmax(nicv))
    return float(nicv[idx]), idx


def _nicv_curve(classes: dict, L: int):
    labels = [c for c in classes if classes[c][0] > 0]
    n = sum(classes[c][0] for c in labels)
    gsum = np.zeros(L); gsumsq = np.zeros(L)
    for c in labels:
        gsum += classes[c][1]; gsumsq += classes[c][2]
    gmean = gsum / n
    gvar = np.maximum(gsumsq / n - gmean * gmean, EPS)
    between = np.zeros(L)
    for c in labels:
        between += classes[c][1] ** 2 / classes[c][0]
    between = np.maximum(between / n - gmean * gmean, 0.0)
    nicv = np.clip(between / gvar, 0.0, 1.0)
    means = {c: (classes[c][1] / classes[c][0]) for c in labels}
    return nicv, means, labels


def harmonic_sweep(recs: np.ndarray, labels: List[str], fs: float, f_clk: float,
                   k_list: List[int], q_list: List[float], c: float = 1.0) -> dict:
    """Sweep NICV of the demodulated envelope over (harmonic ``k``, quality ``Q``).

    ``recs`` is ``(M, L)`` single-shot traces, ``labels`` the class label of each.
    Returns the leakage matrix ``(len(q_list), len(k_list))`` plus the best cell,
    its NICV-over-time curve and per-class envelope templates.
    """
    recs = np.asarray(recs, dtype=np.float64)
    m, L = recs.shape
    fs = float(fs) if fs and fs > 0 else 1.0
    nyq = fs / 2.0

    # Only harmonics whose centre frequency stays below Nyquist are meaningful.
    feasible_k = [int(k) for k in k_list if 0 < k * f_clk < nyq * 0.98]
    if not feasible_k or m == 0:
        return {"available": False,
                "reason": "no feasible harmonics below Nyquist, or no recordings"}

    uniq = sorted(set(labels))
    if len(uniq) < 2:
        return {"available": False, "reason": "need >= 2 classes"}

    # (qi, ki) -> {label: [n, S(L), Q(L)]}
    acc = {(qi, ki): {} for qi in range(len(q_list)) for ki in range(len(feasible_k))}
    scales = np.array([c * fs / (k * f_clk) for k in feasible_k])

    for qi, q in enumerate(q_list):
        wname = cmor_name(q, c)
        for r in range(m):
            coeffs, _ = pywt.cwt(recs[r], scales, wname)
            env = np.abs(coeffs)                          # (len(k), L)
            lab = labels[r]
            for ki in range(len(feasible_k)):
                d = acc[(qi, ki)]
                cell = d.get(lab)
                e = env[ki]
                if cell is None:
                    d[lab] = [1, e.copy(), e * e]
                else:
                    cell[0] += 1; cell[1] += e; cell[2] += e * e

    matrix = np.zeros((len(q_list), len(feasible_k)))
    peaksample = np.zeros((len(q_list), len(feasible_k)), dtype=int)
    for qi in range(len(q_list)):
        for ki in range(len(feasible_k)):
            p, idx = _nicv_peak(acc[(qi, ki)], L)
            matrix[qi, ki] = p
            peaksample[qi, ki] = idx

    bqi, bki = np.unravel_index(int(np.argmax(matrix)), matrix.shape)
    nicv, means, labs = _nicv_curve(acc[(bqi, bki)], L)
    templates = {c_: means[c_].round(6).tolist() for c_ in labs}

    return {
        "available": True,
        "fs": fs,
        "f_clk": float(f_clk),
        "harmonics": feasible_k,
        "q_values": [round(float(q), 4) for q in q_list],
        "c": float(c),
        "leakage": matrix.round(6).tolist(),         # (nQ, nK) peak NICV
        "q_le_k_boundary": [min(float(q_list[-1]) if q_list else 0, float(k)) for k in feasible_k],
        "best": {
            "k": int(feasible_k[bki]),
            "q": round(float(q_list[bqi]), 4),
            "peak_nicv": float(matrix[bqi, bki]),
            "peak_sample": int(peaksample[bqi, bki]),
            "wavelet": cmor_name(q_list[bqi], c),
            "scale": float(c * fs / (feasible_k[bki] * f_clk)),
            "center_freq": float(feasible_k[bki] * f_clk),
        },
        "best_nicv_curve": nicv.round(6).tolist(),
        "best_templates": templates,
        "n_recordings": int(m),
        "classes": labs,
    }
