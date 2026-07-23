# ASSETS — every large file the notebook needs, and how to get it

The inference kernel runs with **Internet OFF**, so every model, index and package must arrive as an
attached Kaggle dataset or kernel output. This page lists all of them.

> For *which* models we evaluated and why, see [`../MODELS.md`](../MODELS.md). This page is only about
> obtaining bytes.

---

## The six attachments

| # | Attachment | Kaggle ref | Type | ~Size | Provides | Notebook looks for |
|---|---|---|---|---|---|---|
| 1 | competition | `bengali-hallucination` | competition | — | the held-out `test set.csv` | the **fixed path** below |
| 2 | Qwen3-32B-AWQ weights | [`lizhecheng/qwen3-32b-awq`](https://www.kaggle.com/datasets/lizhecheng/qwen3-32b-awq) | dataset | ~18 GiB | the judge | `model.safetensors.index.json` |
| 3 | round-2 corpus | [`farhantahsinkhan/bh-corpus-round2`](https://www.kaggle.com/datasets/farhantahsinkhan/bh-corpus-round2) | dataset | ~442 MB | 432,142 retrievable passages | `c1_corpus_round2.jsonl` |
| 4 | idiom LUT | [`farhantahsinkhan/bh-devpack-assets`](https://www.kaggle.com/datasets/farhantahsinkhan/bh-devpack-assets) | dataset | ~22 MB | 10,882-key idiom dictionary | `bagdhara_index.json` |
| 5 | offline wheels + BGE-M3 | `farhantahsinkhan/bh-p2-assets-fi` | kernel output | ~1 GB | pip wheelhouse + encoder | `*.whl`, `sentencepiece.bpe.model` |
| 6 | prebuilt FAISS index | [`farhantahsinkhan/bh-r2-index`](https://www.kaggle.com/code/farhantahsinkhan/bh-r2-index) | kernel output | ~1.6 GiB | `r2.index` | `r2.index` |

All of the above are **public** except #5, the offline wheelhouse — see the note under §5 below.

The test path is **fixed by the rules** and is hardcoded, never constructed:

```
/kaggle/input/competitions/bengali-hallucination/test set.csv
```

The organizers replace the file at that exact path with the ~5,000-row held-out fold.

Assets are discovered by a recursive glob under `/kaggle/input`, so the **dataset slugs do not matter** —
only that a file with the expected name is attached somewhere. #1–#4 are hard-asserted at startup and the
kernel fails loudly and by name if one is missing. #6 is **optional**: without it the kernel rebuilds the
index in-kernel (~50 min) rather than failing.

---

## Where each comes from

### 2 — Qwen3-32B-AWQ weights

The public Kaggle dataset **`lizhecheng/qwen3-32b-awq`**. This is the **stock, unmodified**
`Qwen/Qwen3-32B-AWQ` — open-weight, no fine-tuning, no HF token, loaded with `local_files_only`.

> **This is the only third-party attachment, and it is worth mirroring.** The organizers run the notebook
> unmodified with no tokens; if `lizhecheng/qwen3-32b-awq` is later deleted or made private, the run
> fails and the Phase-2 entry is lost. Re-uploading the weights as our own public Kaggle dataset removes
> that dependency. Attachments #3–#6 are already ours.

### 3 — round-2 corpus (`c1_corpus_round2.jsonl`)

432,142 passages, schema `{id, band, source, passage}`. **Primary source: the public Kaggle dataset
[`farhantahsinkhan/bh-corpus-round2`](https://www.kaggle.com/datasets/farhantahsinkhan/bh-corpus-round2)**
— byte-identical to the copy committed here (both 442,579,339 B, sha256 `305a0be8…4dfe`).

The file is also committed here via **Git LFS**. Note that GitHub's free LFS tier allows 1 GB of bandwidth
per month, so a 442 MB file supports only about two clones before LFS fetches start failing — **treat the
Kaggle dataset as the reliable path** and the git copy as provenance. `git clone` still succeeds when LFS
is throttled; you get a pointer file instead of the corpus.

Composition (see [`../MODELS.md`](../MODELS.md) and `docs/RESULTS.md` for the score impact):

| Band | Passages | Source |
|---|---:|---|
| bn-Wikipedia | 143,057 | Wikipedia |
| banglapedia | 71,229 | Banglapedia |
| literature | 73,282 + 9,175 | literary collections, Bengali-Poem-Dataset (137 poets, 6,070 poems) |
| news | 60,000 | Bengali news media |
| law | 27,104 | bdlaws |
| endict | 15,906 | MinhasKamal/BengaliDictionary |
| idiom | 8,878 + 1,481 | bagdhara |
| gk | 8,633 | general knowledge |
| bcs | 1,275 + 4,508 | BCS Question Bank PDF; LiveMCQ BCS 10th–49th (39 exams) |
| englit | 3,596 | classics.csv, quotes-500k (filtered) |
| other | ~3,000 | phonetics, lexical, proverbs, intl GK, NCTB, gov charters |

All sources are public. The corpus was **leak-filtered against the test/dev sets**; the round-2 build is a
strict superset of v3 (12,203 candidate additions were dropped as already present).

To rebuild it from raw sources: [`../asset_builders/extract_bcs.py`](../asset_builders/extract_bcs.py)
then [`../asset_builders/build_corpus.py`](../asset_builders/build_corpus.py). These are local
provenance scripts with hardcoded paths — edit the paths before running.

### 4 — idiom LUT (`bagdhara_index.json`)

**10,882 keys** mapping each idiom/proverb to its **literal** and **figurative** meanings — the
authoritative evidence for the idiom route, and a large part of the 0.871 → 0.890 jump.

Already public as **`farhantahsinkhan/bh-devpack-assets`**, and committed here at
[`assets/bagdhara_index.json`](../assets/bagdhara_index.json).

This is the authoritative evidence for the idiom route, and a large part of the 0.871 → 0.890 jump.

### 5 — offline wheels + BGE-M3 · `farhantahsinkhan/bh-p2-assets-fi`

Run [`../asset_builders/build_offline_wheels_and_bge.py`](../asset_builders/build_offline_wheels_and_bge.py)
**once** as a Kaggle kernel with **Internet ON** (CPU, ~30 min). It downloads the pinned wheels
(`torch==2.8.0`, `vllm==0.10.2`, `transformers==4.56.2`, `faiss-cpu`, `sentence-transformers`) plus a
`BAAI/bge-m3` snapshot, and emits them as kernel output. Attach that output to the inference kernel.

> ⚠️ **This is the one attachment that is not yet public.** Everything else in the table above can be
> attached by an organizer today. Until `bh-p2-assets-fi` is made public, the Internet-OFF kernel cannot
> be run from outside our account — rebuild it with the script above, or make the existing kernel public.

### 6 — prebuilt FAISS index (`r2.index`)

Run [`../asset_builders/build_faiss_index.py`](../asset_builders/build_faiss_index.py) **once** as a
Kaggle kernel with **GPU T4×2** (~50 min), attaching the corpus dataset. It embeds all 432,142 passages
with BGE-M3 (fp16, batch 64, normalized, `max_seq_length=512` — the parity-verified parameters) into a
FAISS `IndexFlatIP`, and writes `r2.index` plus a manifest recording the corpus MD5.

**Attach it.** It is nominally optional, but on a slow Kaggle node the ~44 min in-kernel fallback can push
the 5,000-row run past the 9-hour wall. The manifest exists so you can prove an index matches its corpus:
the kernel asserts `index.ntotal == len(passages)` at load.

---

## What is *not* here

**No model checkpoint or trained weights of ours.** There are none — the judge is stock
`Qwen/Qwen3-32B-AWQ` with zero fine-tuning. The one fine-tuning run we did complete regressed and was
rejected; see [`../training/qlora_finetune.ipynb`](../training/qlora_finetune.ipynb).

---

## Compliance summary

- **Open-weight model**, loadable from a Kaggle dataset with **no Hugging Face token**.
- **On-disk footprint well under 50 GB** (~18 GiB weights + ~2 GiB index/corpus).
- **No internet at inference**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, pip via
  `--no-index --find-links`.
- **All external data is public**, cited above, and contains no competition test data.
