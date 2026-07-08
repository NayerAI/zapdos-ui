#!/usr/bin/env python3
"""Generate a synthetic zip of npz instruction-trace files for testing.

Each npz mimics the real format: a ``traces`` array and an ``instructions``
entry that casts to ``"add r5, r6\\nnop\\n..."``.  Different files deliberately
use different trace layouts (3-D per-instruction and 2-D whole-sequence) and
different instruction encodings (unicode vs raw bytes) to exercise the loader.

Crucially the traces *leak* the operator: every operator has a distinct bump in
its power template, so NICV should show a clear peak.

Usage:
    python generate_sample_data.py out.zip --files 80 --instr 30 --seg 60
"""
from __future__ import annotations

import argparse
import io
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

OPERATORS = ["add", "sub", "mul", "mov", "ldr", "str", "nop", "and", "orr", "eor"]
# Per-operator leakage strength and the sample where it leaks most.
OP_AMP = {op: 0.6 + 1.4 * i / (len(OPERATORS) - 1) for i, op in enumerate(OPERATORS)}
OP_POS = {op: 0.35 + 0.4 * (i % 3) / 2 for i, op in enumerate(OPERATORS)}  # relative pos


def _template(op: str, seg: int) -> np.ndarray:
    x = np.linspace(0, 1, seg)
    base = 0.15 * np.sin(2 * np.pi * 3 * x)                     # shared clock-ish ripple
    center = OP_POS[op]
    bump = OP_AMP[op] * np.exp(-((x - center) ** 2) / (2 * 0.02))
    # a second, weaker operator-specific feature
    bump += 0.4 * OP_AMP[op] * np.exp(-((x - (center + 0.2)) ** 2) / (2 * 0.01))
    return base + bump


def _random_instruction(rng: np.random.Generator, op: str) -> str:
    if op == "nop":
        return "nop"
    ra, rb = rng.integers(0, 12, size=2)
    if op in ("ldr", "str"):
        return f"{op} r{ra}, [r{rb}]"
    if op == "mov":
        return f"mov r{ra}, r{rb}"
    return f"{op} r{ra}, r{rb}"


def make_file(rng: np.random.Generator, n_instr: int, seg: int, recordings: int,
              noise: float, layout_3d: bool):
    ops = [OPERATORS[i] for i in rng.integers(0, len(OPERATORS), size=n_instr)]
    lines = [_random_instruction(rng, op) for op in ops]
    text = "\n".join(lines)

    # (n_instr, recordings, seg)
    clean = np.stack([_template(op, seg) for op in ops])           # (n_instr, seg)
    data = clean[:, None, :] + noise * rng.standard_normal((n_instr, recordings, seg))
    # add a per-file DC offset (common in real acquisitions)
    data += 0.2 * rng.standard_normal()

    if layout_3d:
        traces = data.astype(np.float32)                            # (n_instr, R, seg)
    else:
        # whole-sequence layout: (recordings, n_instr*seg)
        traces = np.transpose(data, (1, 0, 2)).reshape(recordings, n_instr * seg).astype(np.float32)
    return traces, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=str)
    ap.add_argument("--files", type=int, default=80)
    ap.add_argument("--instr", type=int, default=30)
    ap.add_argument("--seg", type=int, default=60)
    ap.add_argument("--recordings", type=int, default=25)
    ap.add_argument("--noise", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k in range(args.files):
            n_instr = int(rng.integers(max(5, args.instr - 10), args.instr + 10))
            layout_3d = (k % 4 != 0)          # ~1/4 of files use the 2-D layout
            traces, text = make_file(rng, n_instr, args.seg, args.recordings,
                                     args.noise, layout_3d)
            buf = io.BytesIO()
            if k % 2 == 0:
                instructions = np.array(text)                    # 0-d unicode
            else:
                instructions = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)  # bytes
            np.savez_compressed(buf, traces=traces, instructions=instructions)
            zf.writestr(f"dataset/trace_{k:05d}.npz", buf.getvalue())

        # a metadata file that must be ignored
        meta = io.BytesIO()
        np.savez_compressed(meta, meta=np.array("device=STM32F3; fs=50MHz"))
        zf.writestr("dataset/metadata.npz", meta.getvalue())
        zf.writestr("dataset/README.txt", b"synthetic side-channel dataset")

    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB, {args.files} trace files + metadata)")


if __name__ == "__main__":
    main()
