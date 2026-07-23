# Research Papers

The works cited in our technical report, collected here so the repository is self-contained. Filenames
match the BibTeX keys in [`../report/latex/references.bib`](../report/latex/references.bib), so
`\cite{qlora}` in the paper ↔ `qlora.pdf` here.

All are the **arXiv preprint** versions, downloaded from arXiv. Where our bibliography cites a journal or
conference version (FAISS, vLLM, TyDi QA), the published version is behind IEEE/ACM/TACL copyright and is
**not** included — the preprint is.

---

## Contents

| File | Paper | arXiv | License |
|---|---|---|---|
| `qwen3.pdf` | Qwen3 Technical Report | [2505.09388](https://arxiv.org/abs/2505.09388) | arXiv non-exclusive |
| `bgem3.pdf` | BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings | [2402.03216](https://arxiv.org/abs/2402.03216) | CC BY 4.0 |
| `faiss.pdf` | Billion-scale similarity search with GPUs | [1702.08734](https://arxiv.org/abs/1702.08734) | arXiv non-exclusive |
| `vllm.pdf` | Efficient Memory Management for LLM Serving with PagedAttention | [2309.06180](https://arxiv.org/abs/2309.06180) | CC BY 4.0 |
| `awq.pdf` | AWQ: Activation-aware Weight Quantization | [2306.00978](https://arxiv.org/abs/2306.00978) | arXiv non-exclusive |
| `llmjudge.pdf` | Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena | [2306.05685](https://arxiv.org/abs/2306.05685) | arXiv non-exclusive |
| `rag.pdf` | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | [2005.11401](https://arxiv.org/abs/2005.11401) | arXiv non-exclusive |
| `selfcheckgpt.pdf` | SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection | [2303.08896](https://arxiv.org/abs/2303.08896) | CC BY 4.0 |
| `semanticentropy.pdf` | Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation | [2302.09664](https://arxiv.org/abs/2302.09664) | CC BY 4.0 |
| `inside.pdf` | INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection | [2402.03744](https://arxiv.org/abs/2402.03744) | CC BY 4.0 |
| `tydiqa.pdf` | TyDi QA: A Benchmark for Information-Seeking QA in Typologically Diverse Languages | [2003.05002](https://arxiv.org/abs/2003.05002) | arXiv non-exclusive |
| `selfconsistency.pdf` | Self-Consistency Improves Chain of Thought Reasoning | [2203.11171](https://arxiv.org/abs/2203.11171) | CC BY 4.0 |
| `qlora.pdf` | QLoRA: Efficient Finetuning of Quantized LLMs | [2305.14314](https://arxiv.org/abs/2305.14314) | CC BY 4.0 |
| `benhallueval.pdf` | BenHalluEval: A Multi-Task Hallucination Evaluation Framework for Bengali | [2605.31483](https://arxiv.org/abs/2605.31483) | CC BY-NC-SA 4.0 |

The 15th bibliography entry, `datathon2026`, is the
[competition itself](https://www.kaggle.com/competitions/bengali-hallucination), not a paper.

**Copyright.** These are third-party works included for convenience; we claim no rights over any of them,
and each remains under the license shown above. Eight are Creative Commons and are freely
redistributable under their terms. Six (`qwen3`, `faiss`, `awq`, `llmjudge`, `rag`, `tydiqa`) are under
arXiv's non-exclusive distribution licence, which permits free access via arXiv but does not itself grant
third-party redistribution — for those, the arXiv link is the canonical source. Every paper is one click
away at the links above.

---

## How each one is used

Grouped by the role it plays in our work — see [`../MODELS.md`](../MODELS.md) and
[`../docs/RESULTS.md`](../docs/RESULTS.md) for the measurements.

**The system we built**
- `qwen3`, `awq` — the frozen judge: Qwen3-32B in 4-bit AWQ.
- `bgem3`, `faiss` — response-aware dense retrieval over the 432k-passage corpus.
- `vllm` — the serving stack; its PagedAttention/KV-cache model is what our `max_num_seqs=24` admission
  fix is reasoning about (551 → 0 recompute preemptions).
- `llmjudge`, `rag` — the two paradigms we combine: LLM-as-judge, retrieval-augmented.

**Methods we tested and rejected** — each of these is a negative result in our report, not a baseline we
inherited:
- `selfcheckgpt`, `semanticentropy`, `inside` — the black-box/white-box uncertainty family. Our probe
  reached 0.761 in-distribution and collapsed to 0.559 under shift, because C1 errors are *confident*.
- `selfconsistency` — SC@3 gained +0.024, SC@5 was flat: the errors are bias, not variance.
- `qlora` — the recipe behind both of our fine-tunes, which regressed by 0.124 and 0.102.

**Task and data**
- `benhallueval` — the Bengali hallucination evaluation framework behind the competition data.
- `tydiqa` — the Bengali GoldP source; also the subject of our leakage analysis, where ~38% of the public
  test overlaps public sources and 936 rows trace to TyDiQA, which ships gold answers.
