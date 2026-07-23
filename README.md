# অলীকবচন — Bengali LLM Hallucination Detection

### Team **CutiePookieUrza** · ICT Fest Datathon 2026 · Phase-2 solution package

**Public leaderboard macro-F1 `0.913`** — from an **open-weight model with zero fine-tuning**, running
**offline** on **2× T4** in **under 9 hours**.

> **Culture over capacity.** Every point above the 0.838 zero-shot baseline came from *data curation and
> inference-time routing*, not from weight updates. We fine-tuned too — it regressed by 0.124, and we say
> so in full.

---

## Deliverables

| | Where |
|---|---|
| 📄 **Technical report** (4 pp, IEEE) | [`report/CutiePookieUrza_Report.pdf`](report/CutiePookieUrza_Report.pdf) |
| 🎤 **Presentation** (onsite deck, 22 slides) | [`presentation/CUTIEPOOKIEURZA_presentation.pdf`](presentation/CUTIEPOOKIEURZA_presentation.pdf) |
| 📓 **Inference notebook** (the submission) | [`notebook/CUTIEPOOKIEURZA_inference_notebook.ipynb`](notebook/CUTIEPOOKIEURZA_inference_notebook.ipynb) |
| 🧪 **Training notebook** (optional; a negative result) | [`training/CUTIEPOOKIEURZA_training_notebook.ipynb`](training/CUTIEPOOKIEURZA_training_notebook.ipynb) |
| 🔬 **Model journey & per-band results** | [`MODELS.md`](MODELS.md) |
| 🐯 **TigerLLM C1 experiment track** | [`experiments/tigerllm-c1/`](experiments/tigerllm-c1/) |
| 📚 **Cited papers** (14 PDFs) | [`Research Papers/`](Research%20Papers/) |
| 📊 **Results, ablations, efficiency** | [`docs/RESULTS.md`](docs/RESULTS.md) |
| 📦 **Assets & how to obtain them** | [`docs/ASSETS.md`](docs/ASSETS.md) |
| ▶️ **How to run it** | [`docs/REPRODUCE.md`](docs/REPRODUCE.md) |

### Links

- **GitHub** — <https://github.com/farhanishraq17/-CutiePookieUrza---Bengali-LLM-Hallucination-Detection>
- **Kaggle notebook** (certified run reading the required competition path) —
  <https://www.kaggle.com/code/farhantahsinkhan/bh-p2-ftkcheck>
- **Kaggle datasets** —
  [`bh-corpus-round2`](https://www.kaggle.com/datasets/farhantahsinkhan/bh-corpus-round2) ·
  [`bh-devpack-assets`](https://www.kaggle.com/datasets/farhantahsinkhan/bh-devpack-assets) ·
  [`qwen3-32b-awq`](https://www.kaggle.com/datasets/lizhecheng/qwen3-32b-awq)
- **Kaggle kernel (prebuilt FAISS index)** — <https://www.kaggle.com/code/farhantahsinkhan/bh-r2-index>

> `bh-p2-ftkcheck` is the **Internet-ON** variant, published to certify that the pipeline reads the exact
> competition path and reproduces the 0.913 output. It is otherwise **identical** to the submission
> kernel — same judge, prompts, routing, retrieval and all five scheduling optimizations; the only
> differences are that it installs from PyPI rather than the attached wheelhouse and does not set the
> offline environment flags. The **Internet-OFF** kernel in [`notebook/`](notebook/) is the deliverable.

---

## TL;DR for the organizers

1. GPU: **T4 × 2** (`NvidiaTeslaT4`).
2. **Internet: OFF.** All packages, weights, encoder and index load from attached datasets — no downloads,
   no Hugging Face token.
3. The test path is **hardcoded exactly** as required — the notebook reads
   `/kaggle/input/competitions/bengali-hallucination/test set.csv` and writes `submission.csv`.
4. **No fine-tuned model.** The judge is the stock, public **`Qwen/Qwen3-32B-AWQ`**, loaded from an
   attached dataset and unmodified. There is no checkpoint of ours to attach.
5. Runtime: **~7.8 h projected for 5,000 rows** (2,516-row dry run at 5.57 s/row).

---

## The system

![architecture](figures/fig1_architecture.png)

```
pip install from ATTACHED wheels (no internet)
  -> load prebuilt FAISS index (or build it in-kernel if not attached)
  -> embed the ~5k test QUERIES with the ATTACHED BGE-M3        (minutes)
  -> FAISS top-8 retrieval from the 432,142-passage round-2 corpus
  -> route each row: math | idiom | grounded | retrieval | closed-book
  -> judge with Qwen3-32B-AWQ (frozen 0.913 config) + re-ask fallback
  -> write /kaggle/working/submission.csv   (columns: id,label)
```

Three ideas carry the result:

**A curated 432,142-passage Bengali knowledge corpus.** Wikipedia, Banglapedia, news, legal codes, NCTB
textbooks, government charters, BCS exam banks, literature and idioms — public sources, leak-filtered
against the test set. Each expansion wave produced a measured leaderboard gain; the final one was worth
**+0.019** with everything else frozen. *The data is the model.*

**Response-aware retrieval with light injection.** The query is `prompt + response`, which orients
retrieval at the *claimed entity* rather than the question topic (**+0.017**). Passages are truncated to
500 characters — counter-intuitively, this beats full 1200-character context (**+0.044 vs +0.024**),
because the tail of an article contains other facts that the judge misreads as contradictions.

**Category-aware routing.** Each row takes exactly one of five verification paths, each with its own
instruction and evidence source (**+0.019**):

![router](figures/fig2_router.png)

The judge itself is frozen: stock Qwen3-32B-AWQ, temperature 0, reasoning on, 1280-token cap. Turning
reasoning *off* costs −0.075 — the reasoning tokens do real verification work.

---

## Results

![score progression](figures/fig3_score_progression.png)

| System | Phase-2 legal? | macro-F1 |
|---|---|---|
| all-hallucinated baseline | — | 0.314 |
| Qwen3-32B-AWQ zero-shot + thinking | ✓ | 0.838 |
| + bn-wiki retrieval | ✓ | 0.853 |
| + broad corpus (393k) | ✓ | 0.856 |
| + response-aware retrieval | ✓ | 0.871 |
| + category routing | ✓ | 0.890 |
| + corpus v3 | ✓ | 0.894 |
| **+ corpus round-2 (432k) — deployed** | ✓ | **0.913** |
| 4-way diverse ensemble | ✗ (>9 h) | 0.885 |
| QLoRA fine-tune (60k rows) | ✓ | 0.708 (dev) |

The best ensemble we built peaked **below** the deployed single model *and* was disqualified on runtime.
Full breakdown by model and cultural band in [`MODELS.md`](MODELS.md); full ablations in
[`docs/RESULTS.md`](docs/RESULTS.md).

### Efficiency

Same accuracy, moved from disqualified to comfortably legal, on 2× T4:

| Metric | Original | Optimized |
|---|---|---|
| Judge speed | 6.01 s/row | **5.6 s/row** |
| Retrieval | ~53 min | **~2 min** (prebuilt index) |
| KV recompute preemptions | 551 | **0** |
| **5,000-row projection** | **9.3–10 h (DQ)** | **~7.8 h** |
| Prediction fidelity | — | **98.9% identical**; 0-row cross-account drift |

---

## Repository map

```
README.md               this file
MODELS.md               every model evaluated, per-band and per-voter results, the journey
report/                 the 4-page paper (PDF) + LaTeX source + figures
Research Papers/        every work cited in the report, as PDFs, keyed to references.bib
presentation/           the onsite presentation deck
notebook/
  CUTIEPOOKIEURZA_inference_notebook.ipynb
                        THE submission notebook (Internet OFF)
  p2_offline.py         the same code as the validated Kaggle Script
  kernel-metadata.json  Kaggle config (GPU T4x2, Internet OFF) + attachments
training/
  CUTIEPOOKIEURZA_training_notebook.ipynb
                        the Qwen3-32B fine-tuning negative result, annotated
experiments/
  tigerllm-c1/          the TigerLLM C1 track: a 2nd fine-tune that regressed, a
                        calibration dead end, and the retrieval control that won
asset_builders/         one-time builders: FAISS index, offline wheels+BGE-M3, corpus curation
assets/                 c1_corpus_round2.jsonl (432k passages, Git LFS) + bagdhara_index.json
docs/                   ASSETS / REPRODUCE / RESULTS
figures/                architecture, router, and the four result plots
reference/              target_submission_0913.csv — compare your run's output to this
```

`CUTIEPOOKIEURZA_inference_notebook.ipynb` is derived mechanically from `p2_offline.py`, the script that
produced the 0.913 submission; the helper code is byte-identical and the only semantic change is an
early-`return` becoming `raise SystemExit` at notebook top level. Equivalence is checked at the AST level.

---

## Compliance

- **Inference notebook, ≤ 9 h** — measured ~7.8 h projected for 5,000 rows on 2×T4.
- **GPU stated** — T4 × 2.
- **Reproduces the submission** — output matches the 0.913 reference within ~23/2,516 rows (0.9%); the
  residual is vLLM temperature-0 batching nondeterminism (the original drifts the same against itself).
- **Model checkpoint** — not applicable. No fine-tuned or trained model; the judge is the public
  `Qwen/Qwen3-32B-AWQ` loaded from an attached dataset with no HF token and no modification.
- **Test path hardcoded exactly** — `/kaggle/input/competitions/bengali-hallucination/test set.csv`. No
  assumptions about row count, row order or id values.
- **External data** — all public, cited in [`docs/ASSETS.md`](docs/ASSETS.md), leak-filtered, and
  containing no competition test data.

### Validation status (honest)

Two real Kaggle runs certify this pipeline, each covering one half of it:

- **Competition-path read** — [`bh-p2-ftkcheck`](https://www.kaggle.com/code/farhantahsinkhan/bh-p2-ftkcheck)
  (public) reads the exact required path, judges 2,516 rows and lands within 23 rows of the 0.913
  reference. Internet ON, PyPI installs.
- **Offline install** — a full Internet-OFF run with the attached wheelhouse, BGE-M3, weights and
  prebuilt index completed successfully (index load 0.2 min, **7.84 h projected /5k**, wrote
  `submission.csv`).

A single run combining **both** has **not** been executed end to end. The two are independent — the path
read happens after the install — so the combination is low-risk, but we would rather state this than
imply a test we did not run. Details in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

---

## Team

**Md. Farhan Ishraq**, **Farhan Tahsin Khan** — Dept. of Computer Science and Engineering, Islamic
University of Technology · **Tamim Muhammad Rayeed** — Dept. of Nuclear Engineering, University of Dhaka
