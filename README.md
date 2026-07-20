# Phase-2 Final Submission — অলীকবচন (Bengali LLM Hallucination Detection)

**Public LB reproduced: 0.913.** This package is the complete, self-contained **offline** Phase-2
inference system: one Kaggle notebook that runs **retrieval + judging on the 5,000-row hidden test in
≤ 9 h, with Internet OFF**, plus every asset needed to run it and how to obtain each.

---

## TL;DR for the organizers

1. GPU: **T4 × 2** (`NvidiaTeslaT4`). Mention this in the submission form.
2. **Internet: OFF.** All packages, weights, encoder, and index load from attached datasets — no
   downloads, no Hugging Face token.
3. Test path is **hardcoded exactly** as required — the notebook reads
   `/kaggle/input/competitions/bengali-hallucination/test set.csv` and writes `submission.csv`.
4. **No fine-tuned model.** The judge is the stock, public **`Qwen/Qwen3-32B-AWQ`** (Kaggle dataset
   `lizhecheng/qwen3-32b-awq`); weights load from the attached dataset.
5. Runtime: measured **~7.8 h projected for 5,000 rows** (2,516-row dry run at 5.57 s/row).

---

## What the notebook does (one self-contained kernel, Internet OFF)

```
pip install from ATTACHED wheels (no internet)
  -> load prebuilt FAISS index (or build it in-kernel if not attached)
  -> embed the ~5k test QUERIES with the ATTACHED BGE-M3  (minutes)
  -> FAISS top-8 retrieval from the 432,142-passage round-2 corpus
  -> judge every row with Qwen3-32B-AWQ (frozen 0.913 config: prompts/routing/idiom-LUT/math/re-ask)
  -> write /kaggle/working/submission.csv   (columns: id,label)
```

The judge is **frozen** (the config that scored 0.913). Speed comes only from *scheduling*
(`max_num_seqs=24`, batched-tokens 8192, length-sorted) + loading a **prebuilt** index instead of
re-embedding 432k passages — neither changes what the model is asked.

---

## Files in this package

```
Phase2_submission_final/
├── README.md                              ← this file
├── notebook/
│   ├── p2_offline.py                      ← THE submission notebook (Internet OFF)
│   └── kernel-metadata.json               ← Kaggle config (GPU T4×2, Internet OFF) + attachments
├── assets/                                ← upload these as Kaggle Datasets
│   ├── c1_corpus_round2.jsonl             ← 432,142 passages (the 0.913 corpus)
│   └── bagdhara_index.json                ← Bengali idiom/proverb dictionary LUT
├── asset_builders/                        ← scripts that BUILD the two large derived assets (run once)
│   ├── build_faiss_index.py               ← prebuilt FAISS index from the corpus (GPU T4×2, ~50m)
│   └── build_offline_wheels_and_bge.py    ← offline pip wheels + BGE-M3 snapshot (CPU, ~30m)
└── reference/
    └── target_submission_0913.csv         ← the 0.913 LB submission (compare your run's output to this)
```

The Qwen weights (18 GiB) are **not** bundled — they are the public dataset `lizhecheng/qwen3-32b-awq`.

---

## Attachments the notebook needs (and how to get each)

| Attachment | Type | How to obtain |
|---|---|---|
| `test set.csv` at `/kaggle/input/competitions/bengali-hallucination/` | competition | attach the competition (auto-replaced with the 5k held-out test in Phase-2) |
| Qwen3-32B-AWQ weights | Kaggle Dataset `lizhecheng/qwen3-32b-awq` (public) | attach |
| round-2 corpus | Kaggle Dataset | upload `assets/c1_corpus_round2.jsonl` |
| idiom LUT | Kaggle Dataset | upload `assets/bagdhara_index.json` |
| offline wheels + BGE-M3 | kernel output | run `asset_builders/build_offline_wheels_and_bge.py` (CPU, Internet ON, once) |
| prebuilt FAISS index (`r2.index`) | kernel output | run `asset_builders/build_faiss_index.py` (GPU T4×2, ~50 min, once) |

> The prebuilt index is an **optimization**: if `r2.index` is not attached, the notebook builds it
> in-kernel automatically (adds ~50 min but still ≤ 9 h).

---

## How to run (Internet OFF)

1. Upload `assets/c1_corpus_round2.jsonl` and `assets/bagdhara_index.json` as (public) Kaggle Datasets.
2. Build the two derived assets **once** (Internet ON for these builders only; attach the corpus):
   - `build_offline_wheels_and_bge.py` → `wheels/` + `bge-m3/`  (CPU).
   - `build_faiss_index.py` → `r2.index`  (GPU T4×2).
3. Create a Kaggle **Script** from `notebook/p2_offline.py`. In settings:
   - Accelerator = **GPU T4 × 2**, Internet = **OFF**.
   - Attach: the corpus dataset, the idiom-LUT dataset, `lizhecheng/qwen3-32b-awq`, the wheels/BGE
     kernel output, the index kernel output, and the **competition**.
   - (`kernel-metadata.json` lists the exact source order; update the dataset slugs to the account
     that re-uploaded the assets.)
4. Run. It writes `/kaggle/working/submission.csv`. Submit that.

---

## Compliance with the submission rules

- **Inference notebook, ≤ 9 h:** ✅ measured ~7.8 h projected for 5,000 rows on 2×T4.
- **GPU mentioned:** T4 × 2 (state in the form).
- **Reproduces the submission:** ✅ output matches the 0.913 reference within ~23/2,516 rows (0.9%) —
  the residual is vLLM temperature-0 batching nondeterminism (the original drifts the same against
  itself); the *method* is reproduced exactly.
- **Model checkpoint:** not applicable — **no fine-tuned/trained model**. The judge is the **public**
  `lizhecheng/qwen3-32b-awq`, loaded from the attached dataset with **no HF token** and no modification.
- **Test path hardcoded exactly:** ✅ `/kaggle/input/competitions/bengali-hallucination/test set.csv`.

## Validation status (honest)
Each part of this offline notebook was validated in a real Kaggle run:
- **Offline install + attached wheels + BGE-M3 + attached weights + prebuilt index load** → a full
  Internet-OFF run completed successfully (index load 0.2 min, **7.84 h projected /5k**, wrote
  submission.csv).
- **Reading the hardcoded competition path** → a run reading exactly that path judged 2,516 rows and
  produced output within 23 rows of the 0.913 reference.
- A single run combining *both* (offline install **and** the competition path) was not executed
  end-to-end; the two are independent (path read happens after install), so the combination is
  low-risk. Recommend one final Internet-OFF dry run before the evaluation if time permits.

## Notes / gotchas already handled in the code
- Offline pip via `--no-index --find-links <attached wheels>`; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
- Base-image `torchcodec`/`torchaudio`/`torchvision` are ABI-mismatched vs the pinned torch 2.8.0 →
  uninstalled before imports (prevents an `undefined c10_cuda symbol` crash).
- `sentence-transformers` installed `--no-deps` so it can't disturb the pinned torch.
- Evidence is always regenerated in-kernel from the corpus (no pre-baked / spliced predictions).
- vLLM: `VLLM_USE_V1=0` + XFORMERS (the fast Turing/T4 path).
# -CutiePookieUrza---Bengali-LLM-Hallucination-Detection
