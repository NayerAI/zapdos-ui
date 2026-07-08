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

### Metrics

| Metric | What it tells you |
|---|---|
| **NICV** (Normalised Inter-Class Variance) | Primary leakage curve per sample, ∈ [0,1]. `Var(E[X\|op]) / Var(X)`. Peaks = samples that most reveal the operator. |
| **SNR** | Signal-to-noise ratio per sample, `Var(E[X\|op]) / E[Var(X\|op)]` — monotonic with NICV, familiar to SCA practitioners. |
| **Mutual information (bits)** | Gaussian estimate `-½·log₂(1 − NICV)` — leakage in bits. |
| **Per-operator NICV** | One-vs-rest peak NICV per operator: which operators stick out most. |
| **Template attack** | Balanced operator-recovery accuracy of a Gaussian template classifier (model-based, top-K leaky samples) with a confusion matrix, vs. the `1/C` random baseline. |
| **Class templates** | Mean trace per operator, overlaid — where they fan apart is where leakage lives. |
| **Wavelet-domain NICV** | NICV across the CWT **(scale × time)** plane — *where in time-frequency* the operator leaks. |

All of NICV/SNR/MI are computed by **streaming** the whole dataset once with
per-class running moments (`O(operators × samples)` memory), so it scales to
thousands of npz files regardless of size.

### Explore & compare

- **Waveform explorer** — two views over **full-resolution** recordings:
  - **Full trace** — the entire recording (every sample, e.g. all 3500), one line
    per file/recording, for comparing whole waveforms;
  - **Single instruction window** — extract one instruction's window (at its real
    sample position in the trace) and compare operators.

  Both support overlay or aggregate (mean ± 10–90% band), **filtered** by operator
  / instruction index / file and **grouped by class**. E.g. *"show every waveform
  where instruction 10 is a `mov`"* or *"compare the mean trace of every file"*.
- **Wavelet lab** — CWT **scalogram**, multilevel **DWT** decomposition, or the
  **wavelet-domain NICV** heatmap, over any filtered signal, with a choice of
  wavelets (`morl`, `mexh`, `gaus`, `cmor`, …, and `db/sym/coif` for DWT).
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

Two resolutions are used, both shown on the **Overview** tab:

- **NICV** pools per-instruction windows resampled to `ZAPDOS_N_POINTS` (default
  192) so windows from every file/position combine into one leakage curve;
- the **explorer / wavelet lab** keep the **full recording at native resolution**
  (up to `ZAPDOS_EXPLORER_MAX_POINTS`, default 4000) plus each instruction's real
  sample boundaries — so you always see and analyse your actual samples.

---

## API

`POST /api/uploads` (multipart zip) · `GET /api/uploads` · `GET /api/uploads/{id}` ·
`GET /api/uploads/{id}/results` · `DELETE /api/uploads/{id}`
`GET|POST /api/uploads/{id}/comments` · `DELETE /api/comments/{id}`
`GET /api/uploads/{id}/explorer/meta` · `POST /api/uploads/{id}/waveforms` ·
`POST /api/uploads/{id}/wavelet` · `GET /api/wavelets/options`

---

## Project layout

```
backend/app/
  main.py       FastAPI routes + static frontend mount
  analysis.py   instruction decode, trace alignment, streaming NICV/SNR/MI, template attack
  wavelets.py   CWT scalogram, DWT levels, wavelet-domain NICV
  explorer.py   filter/aggregate queries over the reduced per-instruction store
  jobs.py       background pipeline: extract → stream → results + store
  storage.py    SQLite (uploads, comments) + on-disk store/results
  config.py     env-driven tunables
frontend/       vanilla SPA (Plotly, vendored) — dashboard, explorer, wavelet lab, comments
scripts/        synthetic data generator
```

## Tests

```bash
.venv/bin/python -m backend.tests.test_analysis
```
