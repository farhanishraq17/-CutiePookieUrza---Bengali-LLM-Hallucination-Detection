# REPRODUCE — running the inference kernel end to end

Produces `/kaggle/working/submission.csv` from the raw test set, offline, on 2×T4, in under 9 hours.

---

## TL;DR for the organizers

1. Attach the six inputs listed in [`ASSETS.md`](ASSETS.md).
2. Accelerator **GPU T4 × 2** (`NvidiaTeslaT4`), Internet **OFF**.
3. **Restart & Run All** on [`notebook/CUTIEPOOKIEURZA_inference_notebook.ipynb`](../notebook/CUTIEPOOKIEURZA_inference_notebook.ipynb).
4. Submit `/kaggle/working/submission.csv` (columns `id,label`, integers).

The notebook reads `/kaggle/input/competitions/bengali-hallucination/test set.csv` — the exact fixed path,
hardcoded — and makes **no assumption about row count, row order or id values**.

---

## Full procedure

### Step 1 — the data assets are already public

Nothing to upload. Attach these directly:

- [`farhantahsinkhan/bh-corpus-round2`](https://www.kaggle.com/datasets/farhantahsinkhan/bh-corpus-round2) — the 432,142-passage corpus
- [`farhantahsinkhan/bh-devpack-assets`](https://www.kaggle.com/datasets/farhantahsinkhan/bh-devpack-assets) — the idiom LUT
- [`lizhecheng/qwen3-32b-awq`](https://www.kaggle.com/datasets/lizhecheng/qwen3-32b-awq) — the judge weights

The copies in [`assets/`](../assets/) are byte-identical to the Kaggle datasets; they are committed for
provenance, not because you need to re-upload them.

### Step 2 — the derived assets

| Asset | Kaggle ref | Rebuild with | Accelerator | Time |
|---|---|---|---|---|
| prebuilt FAISS index | [`bh-r2-index`](https://www.kaggle.com/code/farhantahsinkhan/bh-r2-index) ✅ public | [`build_faiss_index.py`](../asset_builders/build_faiss_index.py) | GPU T4×2 | ~50 min |
| offline wheels + BGE-M3 | `bh-p2-assets-fi` ⚠️ not public | [`build_offline_wheels_and_bge.py`](../asset_builders/build_offline_wheels_and_bge.py) | CPU | ~30 min |

Both are **one-time** builds; the builders need Internet ON, the inference kernel never does.

### Step 3 — create and configure the inference kernel

Upload [`notebook/CUTIEPOOKIEURZA_inference_notebook.ipynb`](../notebook/CUTIEPOOKIEURZA_inference_notebook.ipynb) (or push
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

Each half of this kernel was validated in a real Kaggle run:

- **Offline install + attached wheels + BGE-M3 + attached weights + prebuilt index load** — a full
  Internet-OFF run completed successfully (index load 0.2 min, **7.84 h projected /5k**, wrote
  `submission.csv`).
- **Reading the hardcoded competition path** —
  [`bh-p2-ftkcheck`](https://www.kaggle.com/code/farhantahsinkhan/bh-p2-ftkcheck), public, reads exactly
  that path, judges 2,516 rows and produces output within 23 rows of the 0.913 reference.
- A single run combining **both** (offline install *and* the competition path) has **not** been executed
  end to end. The two are independent — the path read happens after the install — so the combination is
  low-risk, but we would rather state this than imply a test we did not run. One final Internet-OFF dry
  run before evaluation is the recommended last check.

### The two kernels, and why there are two

| | `p2_offline.py` (this repo) | [`bh-p2-ftkcheck`](https://www.kaggle.com/code/farhantahsinkhan/bh-p2-ftkcheck) |
|---|---|---|
| Internet | **OFF** | ON |
| pip source | attached wheelhouse (`--no-index --find-links`) | live PyPI |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | set | not set |
| Judge, prompts, routing, retrieval | — | **identical** |
| All five scheduling optimizations | — | **identical** |
| Purpose | **the submission** | certify the competition-path read |

The two differ **only** in how packages arrive. `bh-p2-ftkcheck` exists because validating the path fix
did not require the wheelhouse, and running it online removed a variable from that test. Everything that
determines the *predictions* is the same file.

**The offline kernel is the deliverable**: a code-competition run with Internet disabled would fail every
pip install in the online variant and write no `submission.csv`.
