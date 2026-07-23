# REPRODUCE — running the inference kernel end to end

Produces `/kaggle/working/submission.csv` from the raw test set, offline, on 2×T4, in under 9 hours.

---

## TL;DR for the organizers

1. Attach the six inputs listed in [`ASSETS.md`](ASSETS.md).
2. Accelerator **GPU T4 × 2** (`NvidiaTeslaT4`), Internet **OFF**.
3. **Restart & Run All** on [`notebook/inference.ipynb`](../notebook/inference.ipynb).
4. Submit `/kaggle/working/submission.csv` (columns `id,label`, integers).

The notebook reads `/kaggle/input/competitions/bengali-hallucination/test set.csv` — the exact fixed path,
hardcoded — and makes **no assumption about row count, row order or id values**.

---

## Full procedure

### Step 1 — upload the two committed assets as Kaggle Datasets

- `assets/c1_corpus_round2.jsonl` → a dataset providing `c1_corpus_round2.jsonl`
- `assets/bagdhara_index.json` → a dataset providing `bagdhara_index.json`

### Step 2 — build the two derived assets, once

Both are **one-time** builds. Run them as separate kernels, then attach their outputs.

| Script | Accelerator | Internet | Time | Output |
|---|---|---|---|---|
| [`asset_builders/build_offline_wheels_and_bge.py`](../asset_builders/build_offline_wheels_and_bge.py) | CPU | **ON** | ~30 min | `wheels/` + `bge-m3/` |
| [`asset_builders/build_faiss_index.py`](../asset_builders/build_faiss_index.py) | **GPU T4×2** | ON | ~50 min | `r2.index` + manifest |

Internet is ON for *these builders only*. The inference kernel itself never touches the network.

### Step 3 — create and configure the inference kernel

Upload [`notebook/inference.ipynb`](../notebook/inference.ipynb) (or push
[`notebook/p2_offline.py`](../notebook/p2_offline.py) as a Script — they are code-equivalent).

Settings, per [`notebook/kernel-metadata.json`](../notebook/kernel-metadata.json):

```json
"enable_gpu": "true",
"enable_internet": "false",
"machine_shape": "NvidiaTeslaT4"
```

Attach: the competition · the Qwen weights dataset · the corpus dataset · the idiom-LUT dataset · the
wheels/BGE kernel output · the index kernel output.

> ⚠️ **`machine_shape` must be `"NvidiaTeslaT4"`.** The value `"Gpu"` allocates a single P100, on which
> this kernel dies — the model is configured for tensor-parallel across two T4s.

### Step 4 — Restart & Run All

Expect roughly, on 5,000 rows:

| Stage | Time |
|---|---|
| offline pip install | ~5 min |
| load prebuilt index + corpus | ~0.2 min *(~50 min if the index is not attached)* |
| embed ~5k queries + FAISS top-8 | ~3 min |
| load Qwen3-32B-AWQ across 2×T4 | ~10 min |
| **judge** | **~7 h** |
| **total** | **~7.8 h** (fast node) to **~9.0 h** (slow node) |

Progress prints after every 400-row chunk with a live 5,000-row projection, and `submission.csv` is
**rewritten after each chunk** — a kernel that dies late still leaves a valid partial submission.

---

## Verifying a run

The final cell writes `run_meta.json` (per-stage timings, routing distribution, prediction counts, parse
statistics, the config) and prints the 5,000-row projection.

On the **public** 2,516-row test you can diff against the deployed submission:

```python
import pandas as pd
ref = pd.read_csv("reference/target_submission_0913.csv")
sub = pd.read_csv("/kaggle/working/submission.csv")
print((ref.label.values != sub.label.values).sum(), "rows differ")
```

Expect **~0–27 rows (≤1.1%)**. That residual is vLLM temperature-0 batching nondeterminism — the original
0.913 run drifts by the same margin against itself. With the length-sorted schedule the run is
deterministic enough that two independent Kaggle accounts on different GPU pairs produced **byte-identical**
output (2,516/2,516 rows).

---

## Things that will bite you

- **`machine_shape: "Gpu"` → P100 → dead.** See above.
- **Torch ABI mismatch.** The base image's `torchcodec`/`torchaudio`/`torchvision` are built against a
  different torch; importing `sentence-transformers` pulls them in and crashes with
  `undefined symbol: ...c10_cuda...`. The kernel uninstalls all three before any import. Do not "fix"
  this by reinstalling them.
- **`sentence-transformers` must install `--no-deps`**, or it will disturb the pinned torch 2.8.0.
- **vLLM settings are load-bearing.** `VLLM_USE_V1=0` and the XFORMERS backend are the fast Turing/T4
  path; `max_num_seqs=24` matches admission to the real KV capacity (the default 256 over-admits and cost
  us 551 recompute preemptions).
- **Never splice predictions.** Evidence is always regenerated in-kernel; `retr`/`retr_r` are stripped on
  load. Reusing cached predictions when the evidence has changed once gave us a confident, meaningless
  score. Every judge run regenerates the full set.
- **Every corpus loader abstains gracefully** (returns empty/`None`) if its dataset is absent, so a
  partial attach silently *degrades* the score instead of crashing — which is exactly why the kernel
  hard-asserts each required input by name at startup. Do not remove those asserts.

---

## Validation status (honest)

Each part of this offline kernel was validated in a real Kaggle run:

- **Offline install + attached wheels + BGE-M3 + attached weights + prebuilt index load** — a full
  Internet-OFF run completed successfully (index load 0.2 min, **7.84 h projected /5k**, wrote
  `submission.csv`).
- **Reading the hardcoded competition path** — a run reading exactly that path judged 2,516 rows and
  produced output within 23 rows of the 0.913 reference.
- A single run combining **both** (offline install *and* the competition path) has **not** been executed
  end to end. The two are independent — the path read happens after the install — so the combination is
  low-risk, but we would rather state this than imply a test we did not run. One final Internet-OFF dry
  run before evaluation is the recommended last check.
