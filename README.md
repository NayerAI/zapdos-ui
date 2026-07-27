# ⚡ Zapdos — Instruction Leakage Analysis

Upload a zip of side-channel **instruction traces**, and Zapdos measures how much
those traces leak about each instruction's **operator** (mnemonic) — using
**NICV** and several complementary metrics — then lets you explore the raw
waveforms and play with wavelet transforms, all per-dataset, with comments.

<sub>NICV · SNR · Mutual information · Model-based template attack · Waveform explorer · CWT/DWT wavelet lab · Wavelet-domain NICV</sub>

---

## What it does

You upload a **`.zip`** containing a directory of **`.npz`** files (thousands are
fine; a lone metadata file is ignored). Each npz has:

- **`traces`** — the power/EM recordings, and
- **`instructions`** — which, cast to a string, looks like `"add r5, r6\nnop\n…"`.

Each instruction is executed with **25 recordings** (repeat acquisitions). Zapdos
segments the trace per instruction, extracts each instruction's **operator**
(the first token — `add`, `nop`, `ldr`, …), and asks: *how much does the trace
reveal which operator ran?*

### Metrics — with a **selectable NICV class**

You choose *what labels each trace*, and NICV is computed **over the whole trace**
so the curve shows **where** in the recording that field leaks. Candidate class
definitions are discovered automatically (any instruction position whose
operator — or operand — takes ≥2 values), ranked by peak leakage. E.g. pick
*"operator @ instruction 10"* and see a sharp NICV peak at the sample where that
instruction executes.

| Metric | What it tells you |
|---|---|
| **NICV** (Normalised Inter-Class Variance) | Full-trace leakage curve, ∈ [0,1]. `Var(E[X\|class]) / Var(X)`. Peaks = samples that most reveal the chosen field. |
| **SNR** | `Var(E[X\|class]) / E[Var(X\|class)]` — monotonic with NICV. |
| **Mutual information (bits)** | Gaussian estimate `-½·log₂(1 − NICV)`. |
| **Per-class NICV** | One-vs-rest peak NICV per class value. |
| **Template attack** | Balanced class-recovery accuracy of a Gaussian template classifier + confusion matrix, vs. the `1/C` baseline. |
| **Class templates** | Mean full trace per class value, overlaid. |

NICV moments are accumulated **per file** (one pass over its recordings) and
distributed to every candidate class definition, so a whole dataset is analysed
in one streaming pass with small memory.

### Explore & compare

- **Waveform explorer** — plots one **aggregated full-resolution trace per file**.
  Choose the **aggregator** over the recordings (mean / median / first / last /
  min / max / std). **Add/remove filter clauses** on the instruction sequence —
  operator *and/or* operands at a chosen instruction index — combined with **AND
  or OR** (e.g. *"instr 10 = `mov` **or** instr 10 = `adcs`"*). Overlay or
  aggregate (mean ± 10–90% band); colour by file or by the operator at a position.
- **Wavelet lab** — the same aggregator + AND/OR filters produce a **list of
  matching traces**; click one to see its **CWT scalogram** or **multilevel DWT**.
  Tunable wavelet (`morl`, `mexh`, `gaus`, `cmor`, …; `db/sym/coif` for DWT), scale
  count and range, mean-centering and log-power. **Mark traces as "compare"** to
  view several scalograms side by side, or switch to **Difference (A − B)** to see
  a signed scalogram-difference heatmap of two traces.
- **Harmonic sweep** — a power trace is a clock carrier + harmonics, AM-modulated
  by switching activity, so each harmonic is a copy of the same leak at a different
  SNR. The sweep demodulates every clock harmonic *k* with a complex-Morlet
  (`cmorB-C`) wavelet tuned to *k·f_clk* (a band-pass + Hilbert envelope) and
  measures the **NICV of that envelope** at each quality factor *Q*, over a chosen
  NICV class. It renders a **leakage heatmap over (harmonic, Q)** with the
  **Q ≲ k** cycle-resolving boundary (a filter rings for ~Q carrier cycles, so
  higher harmonics afford more selectivity), the winning (k, Q) and where it leaks
  in time, and the demodulated class envelopes. The sample rate is read from a
  metadata npz when present and `f_clk` is auto-estimated from the trace FFT (both
  overridable). `cmorB-C` has centre frequency ≈ C and `Q ≈ 1.9·C·√B`, so
  `B = (Q/1.9C)²` and the scale for *f* is `a = C·fs/f`.
- **Comments** — attach notes to each uploaded dataset.

---

## Run it

### Docker Compose (behind Caddy)

The provided `docker-compose.yml` mirrors a Caddy-fronted setup: the app listens
on `:8000` inside the external `caddy_net`, and **all persistent data lives under
`/data`**, bind-mounted to `./data` on the host.

```bash
docker compose up --build -d
```

Tunables live in `app.env`. Point your Caddy service at `zapdos:8000` — see
`Caddyfile.example` (remember to raise the request body limit for large zips).

If you don't already have the shared network:
```bash
docker network create caddy_net
```

### Local (no Docker)

```bash
./run.sh                       # creates .venv, installs deps, serves on :8000
# then open http://127.0.0.1:8000
```

### Generate synthetic test data

The data generator writes a zip with operator-dependent leakage baked in (so NICV
shows a clear peak), and deliberately mixes trace layouts + a metadata file to
ignore:

```bash
.venv/bin/python scripts/generate_sample_data.py sample.zip --files 80 --instr 30
```
Upload `sample.zip` in the UI.

---

## Data format & assumptions

Zapdos is defensive about the exact `traces` layout and auto-detects, per file:

- **2-D `(R, total)`** — `R` recordings of the whole instruction sequence (e.g.
  `(2000, 3500)`), split into `n_instr` equal windows. *This is the common case.*
- **3-D `(n_instr, R, S)`** in any axis order — already segmented per instruction;
- **2-D `(n_instr, S)`** — one recording per instruction;
- **1-D** — a single recording split into windows.

`instructions` may be a unicode/0-d string, an object array of lines, or a
`uint8` byte array; all decode to the newline-joined text.

Everything works on the **full recording at native resolution** (up to
`ZAPDOS_EXPLORER_MAX_POINTS`, default 4000 samples; longer traces are downsampled
for display) plus each instruction's real sample boundaries — so NICV, the
explorer and the wavelet lab all operate on your actual samples. The detected
layout and resolution are shown on each dataset's **Overview** tab.

---

## API

`POST /api/uploads` (multipart zip) · `GET /api/uploads` · `GET /api/uploads/{id}` ·
`GET /api/uploads/{id}/results` (includes the ranked NICV class definitions) ·
`DELETE /api/uploads/{id}` · `GET|POST /api/uploads/{id}/comments` ·
`DELETE /api/comments/{id}` · `GET /api/uploads/{id}/explorer/meta` ·
`POST /api/uploads/{id}/waveforms` (clauses + aggregator) ·
`POST /api/uploads/{id}/traces` (filtered trace list) ·
`POST /api/uploads/{id}/wavelet` (file_index or clauses) ·
`POST /api/uploads/{id}/wavelet/diff` · `GET /api/wavelets/options` ·
`GET /api/uploads/{id}/sweep/meta` · `POST /api/uploads/{id}/sweep`

---

## Project layout

```
backend/app/
  main.py       FastAPI routes + static frontend mount
  analysis.py   instruction/operand parsing, trace alignment, NICV/SNR/MI + template attack
  leakage.py    multi-class-def full-trace NICV engine + recording aggregators
  wavelets.py   CWT scalogram (+ difference) + multilevel DWT
  sweep.py      clock-harmonic × Q envelope-NICV sweep + f_clk estimation
  explorer.py   aggregator/clause queries, trace listing, sweep recordings
  jobs.py       background pipeline: extract → stream → class defs + aggregator store
  storage.py    SQLite (uploads, comments) + on-disk store/results
  config.py     env-driven tunables
frontend/       vanilla SPA (Plotly, vendored) — dashboard, explorer, wavelet lab, comments
scripts/        synthetic data generator
```

## Tests

```bash
.venv/bin/python -m backend.tests.test_analysis
```
