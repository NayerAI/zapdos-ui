"""Unit tests for the clock-harmonic × Q leakage sweep."""
import numpy as np

from backend.app import sweep


def test_estimate_fclk_finds_carrier():
    fs = 1000.0
    n = 4096
    t = np.arange(n)
    f0 = 50.0
    x = np.sin(2 * np.pi * f0 * t / fs) + 0.01 * np.random.default_rng(0).standard_normal(n)
    f_clk, fs_used = sweep.estimate_fclk(x, fs)
    assert fs_used == fs
    assert abs(f_clk - f0) < fs / n * 3          # within a few FFT bins


def test_q_from_and_cmor_name():
    b = sweep.b_from_q(4.0, 1.0)
    assert b > 0
    assert sweep.cmor_name(4.0, 1.0).startswith("cmor")


def test_harmonic_sweep_finds_leaking_harmonic():
    """Only the 3rd harmonic carries class-dependent amplitude; sweep must find k=3."""
    fs = 1.0
    f_clk = 0.02                                  # fundamental period 50 samples
    L = 512
    t = np.arange(L)
    rng = np.random.default_rng(1)
    k0 = 3
    gains = {"a": 0.0, "b": 0.6, "c": 1.2}
    recs, labels = [], []
    for _ in range(30):
        for c, g in gains.items():
            carrier = np.sin(2 * np.pi * 1 * f_clk * t)          # fundamental, no leak
            leak = g * np.sin(2 * np.pi * k0 * f_clk * t)        # 3rd harmonic leaks
            x = carrier + leak + 0.05 * rng.standard_normal(L)
            recs.append(x); labels.append(c)
    res = sweep.harmonic_sweep(np.array(recs), labels, fs, f_clk,
                               list(range(1, 6)), [1.0, 2.0], c=1.0)
    assert res["available"]
    assert res["best"]["k"] == k0                 # the leaking harmonic wins
    mat = np.array(res["leakage"])
    ki = res["harmonics"].index(k0)
    assert mat[:, ki].max() > 0.5                 # strong leak at k0
    # a non-leaking harmonic (fundamental) should be much weaker
    k1 = res["harmonics"].index(1)
    assert mat[:, k1].max() < mat[:, ki].max()


def test_harmonic_sweep_needs_classes():
    recs = np.random.default_rng(0).standard_normal((10, 128))
    out = sweep.harmonic_sweep(recs, ["a"] * 10, 1.0, 0.05, [1, 2], [1.0])
    assert out["available"] is False


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("all sweep tests passed")
