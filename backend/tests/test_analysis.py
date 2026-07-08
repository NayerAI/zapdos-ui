"""Unit tests for the leakage analysis core.

Run with:  .venv/bin/python -m pytest backend/tests   (or plain python, see bottom)
"""
import numpy as np

from backend.app import analysis


def test_decode_instructions_variants():
    text = "add r5, r6\nnop\nldr r1, [r2]"
    assert analysis.decode_instructions(np.array(text)) == ["add r5, r6", "nop", "ldr r1, [r2]"]
    b = np.frombuffer(text.encode(), dtype=np.uint8)
    assert analysis.decode_instructions(b) == ["add r5, r6", "nop", "ldr r1, [r2]"]
    arr = np.array(["add r5, r6", "nop"])
    assert analysis.decode_instructions(arr) == ["add r5, r6", "nop"]


def test_operator_of():
    assert analysis.operator_of("add r5, r6") == "add"
    assert analysis.operator_of("NOP") == "nop"
    assert analysis.operator_of("ldr r1, [r2]") == "ldr"


def test_alignment_layouts():
    n = 4
    # 3-D (n, R, S)
    a = analysis.align_traces_to_instructions(np.zeros((n, 25, 10)), n)
    assert len(a.segments) == n and a.segments[0].shape == (25, 10)
    # 2-D whole-sequence (25, n*S)
    a = analysis.align_traces_to_instructions(np.zeros((25, n * 10)), n)
    assert len(a.segments) == n and a.segments[0].shape == (25, 10)
    # 2-D (n, S) one recording per instruction
    a = analysis.align_traces_to_instructions(np.zeros((n, 12)), n)
    assert len(a.segments) == n and a.segments[0].shape == (1, 12)


def test_nicv_detects_perfect_leakage():
    """With class-separated means and tiny noise, NICV -> ~1 at the leaky sample."""
    rng = np.random.default_rng(0)
    acc = analysis.LeakageAccumulator(n_points=5)
    for _ in range(200):
        for label, level in [("add", 0.0), ("sub", 5.0), ("mul", 10.0)]:
            rec = rng.normal(0, 0.01, size=(1, 5))
            rec[0, 2] += level                     # leak only at sample 2
            acc.add(label, rec)
    r = acc.compute()
    nicv = np.array(r["nicv"])
    assert r["peak_sample"] == 2
    assert nicv[2] > 0.99                            # near-perfect leakage
    assert nicv[0] < 0.1                             # no leakage elsewhere
    assert r["template_attack"]["accuracy"] > 0.95


def test_nicv_zero_when_no_leakage():
    rng = np.random.default_rng(1)
    acc = analysis.LeakageAccumulator(n_points=4)
    for _ in range(300):
        for label in ["a", "b"]:
            acc.add(label, rng.normal(0, 1.0, size=(1, 4)))
    nicv = np.array(acc.compute()["nicv"])
    assert nicv.max() < 0.05                         # classes are indistinguishable


def test_resample():
    seg = np.arange(10, dtype=float)[None, :]
    out = analysis.resample_segment(seg, 20)
    assert out.shape == (1, 20)
    assert abs(out[0, 0] - 0.0) < 1e-9 and abs(out[0, -1] - 9.0) < 1e-9


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all tests passed")
