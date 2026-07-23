# RESULTS — system progression, ablations, efficiency

System-level evidence: which levers moved the score, which did not, and how the same-accuracy system was
re-engineered to fit the 9-hour budget.

> For *model*-level results (per-band, per-voter, the ensembling study, fine-tuning), see
> [`../MODELS.md`](../MODELS.md).

Two evaluation surfaces are used throughout and always labelled: the **public leaderboard (LB)**, macro-F1
over 2,516 rows, and a **local dev** surface (299 labelled rows / 510 adjudicated hard rows).

---

## 1. Score progression

![score progression](../figures/fig3_score_progression.png)

| # | System | Surface | macro-F1 | Δ | Lever |
|---|---|---|---|---|---|
| 0 | all-hallucinated | LB | 0.314 | — | pipeline lock; revealed macro-F1, base rate ~46% |
| 1 | Qwen3-32B-AWQ zero-shot + thinking | LB | **0.838** | — | strong frozen reasoning judge |
| 2 | + bn-Wikipedia BGE-M3 retrieval | LB | 0.853 | +0.015 | RAG, light 500-char injection |
| 3 | + broad corpus (393k) | LB | 0.856 | +0.003 | corpus breadth |
| 4 | + response-aware retrieval + SYS_G3 | LB | **0.871** | +0.015 | query = prompt **+ response** |
| 5 | + category routing (idiom LUT, strict math, re-ask) | LB | **0.890** | +0.019 | **routing** |
| 6 | + corpus v3 (413,023 passages) | LB | 0.894 | +0.004 | BCS bank + dictionary evidence |
| 7 | **+ corpus round-2 (432,142 passages)** | LB | **0.913** | **+0.019** | **corpus curation** |

Retrieval + data + routing carried a frozen judge from **0.838 → 0.913 (+0.075)** with **zero trained
parameters**. The two largest jumps are routing and the final corpus wave.

---

## 2. What worked

| Lever | Effect | Why |
|---|---|---|
| **Dense retrieval, light injection** (top-3 @ 500 chars) | **+0.044** dev (0.818 → 0.8627) | brings the missing C1 fact to the judge; short spans keep the answer and drop the distractor tail |
| **Response-aware query** (prompt + response) | **+0.017** on the null-context slice | retrieves evidence about the *claimed entity*, not just the question topic |
| **Low similarity gate** (0.40, vs 0.55 / 0.70) | broad plateau, low gate best | even low-confidence hits from a broad corpus are net-positive |
| **Grounded extract-then-verify** (SYS_G3) | +0.006 on grounded rows | decompose claims; treat imprecise/partial as faithful |
| **Idiom dictionary route** (F1/F2A) | part of **+0.019** LB | an authoritative lexicon resolves literal-vs-figurative |
| **Strict self-solve math** (F3A) | **+0.03** on the control band | stops the judge rubber-stamping the response's own arithmetic |
| **Re-ask fallback** (F5) | unparsed 3% → **<1%** | recovers rows that never emitted a verdict |
| **Corpus expansion**, each wave | +0.015 / +0.003 / +0.004 / **+0.019** | more retrievable Bengali facts ⇒ smaller C1 knowledge gap |

### The corpus is the model

![corpus vs score](../figures/fig5_corpus_vs_score.png)

| Passages | LB | Build |
|---:|---:|---|
| — | 0.838 | no retrieval |
| 143,057 | 0.853 | bn-wiki only |
| 393,750 | 0.856 | broad |
| 413,023 | 0.894 | v3 |
| **432,142** | **0.913** | **round-2 (final)** |

The cleanest isolated measurement is the last step: **+0.019 LB with everything else frozen**. The round-2
wave added 19,119 gap-mined passages — BCS exam Q&A from 39 LiveMCQ papers (10th–49th), English-literature
attributions, Bengali poems, idioms and proverbs — targeted at deserts identified by auditing which rows
retrieval was failing to cover.

---

## 3. What failed

| Idea | Result | Mechanism |
|---|---|---|
| Self-consistency (temp 0.7) | SC@3 +0.024, **SC@5 flat** | error is *bias*, not variance — the model is confidently wrong |
| Few-shot prompting | **−0.002**, 2.5× slower | a strong judge is already well-instructed |
| Leniency prompting | +0.003 (noise) | prompt space exhausted quickly |
| Full-passage retrieval (1200 chars) | +0.024 (vs light's +0.044) | distractor tail text triggers false alarms |
| Anti-distractor prompt SYS_R v2 | worse than v1 (F1_hallu 0.833 → 0.82) | blanket leniency discards correct catches too |
| Router flag **F2B** (grammar → retrieval) | −7 net on 510 | grammar rows need *rule application*, not evidence |
| Router flag **F4** (entity-confusion guard) | −7 net on 510 | over-triggers, discards useful evidence |
| In-kernel rerank (widen top-6 + ground + route) | LB 0.890 → **0.886** | floats topical-but-wrong distractors |
| fp8 KV cache *(speed)* | **−0.017** | precision loss flips borderline attention |
| Evidence trim, 500 → 350 chars *(speed)* | **−0.02** | drops answer-bearing text |
| GPTQ-Int4 swap *(speed)* | slower (6.2 s/row) **and** −0.01 | AWQ decode is already optimal on T4 |
| **Thinking-off** *(speed)* | **−0.075** | reasoning tokens do real verification work |

F2B and F4 ship **OFF**; the flags are still in the code so the decision is auditable.

> **A methodology note we paid for.** One evaluation harness reused cached predictions for rows whose
> *evidence* had changed, and returned a confident 0.8756 that meant nothing. Since then every judge run
> regenerates all predictions from scratch — no splicing, ever. The inference kernel enforces this by
> stripping `retr`/`retr_r` on load.

---

## 4. Efficiency — fitting 5,000 rows in ≤ 9 h

![efficiency](../figures/fig6_efficiency.png)

**Hardware:** 2× NVIDIA T4 (16 GB, sm_75, no NVLink), Kaggle · vLLM 0.10.2 · torch 2.8.0+cu128 ·
Qwen3-32B-AWQ (4-bit). **Constraint: < 9 h or disqualified.**

### The problem

The 0.913 pipeline as scored in Phase 1 was **two kernels** and would have been **disqualified** at
Phase-2 scale: judge **6.01 s/row**, retrieval re-embedding 432k passages every run (**~53 min**),
projecting **~9.3–10 h** for 5,000 rows.

Root cause from per-row logs: on 2×T4 the KV cache holds only ~5.5× a 4096-token request, but vLLM's
default `max_num_seqs=256` **over-admits** → **551 `RECOMPUTE` preemptions** (evict + re-prefill).

### The fixes

| # | Optimization | Effect |
|---|---|---|
| L1 | **Prebuilt FAISS index** attached as a dataset | retrieval **53 min → ~2 min** |
| L2 | **`max_num_seqs = 24`** (from 256) | **551 → 0** recompute preemptions |
| L3 | `max_num_batched_tokens = 8192` | fewer scheduler stalls |
| L4 | **Length-sorted scheduling** | steadier throughput; also makes the run deterministic |
| L5 | `max_model_len` 4096 → 3584, ctx cap 3500 → 2800 | frees KV blocks |

L2–L4 are **scheduling-only** — they change *when* rows are processed, never what the model is asked.
L1 is mathematically identical retrieval. L5 is the only input-touching change and affects ~8 long rows.

### Before → after

| Metric | Original | **Optimized** | Gain |
|---|---|---|---|
| Judge speed | 6.01 s/row | **5.6 s/row** | ~7% |
| Retrieval | ~53 min | **~2 min** | **~26×** |
| KV recompute preemptions | 551 | **0** | — |
| **5,000-row projection** | **9.3–10 h (DQ)** | **~7.8 h** | **fits** |
| Prediction fidelity vs 0.913 | — | **98.9% identical** (27/2,516) | drift = temp-0 batching nondeterminism |
| Cross-account reproducibility | drifts ~10–25 rows | **0-row diff** (2 accounts, 2 machines) | length-sorted schedule is deterministic |
| dev-299 accuracy gate | 0.9090 | **0.9056** (floor 0.9040) | held |

**Node variance, stated honestly.** Kaggle T4 nodes vary ~±12%; we measured **5.57, 5.72 and 6.39 s/row**
on different physical nodes, so the 5,000-row projection is a **range, ~7.8 h (fast) to ~9.0 h (slow)**.
The prebuilt index is therefore **mandatory**, not an optimization — the in-kernel fallback adds ~44 min
and can push a slow node over the wall.

---

## 5. Two things we are not claiming

### The leaderboard has a leak, and it is not ours

**~38% of the Phase-1 public test (963/2,516 prompts) appears verbatim in public datasets**, 936 of them
in **TyDiQA-GoldP — which ships gold answers**. A naive "does the response contain the gold answer" lookup
scores **92.9%** on the 112 matching rows of the labelled sample **with zero inference**.

This is why public scores above 0.95 should be read as **source lookup rather than judging**, and why we
expect them to fall on the held-out fold. Our system is built to generalise to that fold: it retrieves
over a curated corpus rather than matching against the test's source datasets. We report this because it
also bounds *our own* number — 0.913 on a partially-overlapping test is not 0.913 on clean data.

### The label ceiling

Audited ground-truth errors (including antonym-glossed answers marked faithful) cap the honest macro-F1
at roughly **0.90–0.92**. We are at the top of that band, and we do not read the remaining gap to 1.0 as
available headroom.

Other limitations: our corpus was assembled by scraping and cleaning, so coverage gaps and OCR noise
remain; the synthetic 5,100-row band-eval set **failed to reproduce** the idiom/C1 gains that moved the
real leaderboard (offline dev metrics can miss the exact lever that matters); and vLLM at temperature 0
is not bitwise deterministic under batching, so "reproduces" means within ~1% unless the length-sorted
schedule is used.

---

## Sources

Every number above comes from our experiment logs and is reproduced without alteration:
`03_EXPERIMENTS_ABLATIONS_FAILURES.md`, `04_EFFICIENCY_OPTIMIZATION.md`,
`06_RESULTS_FIGURES_LIMITATIONS.md`, `CORPUS_BANDS.md`, `CORPUS_ROUND2.md`, `ERROR_ANALYSIS_0871.md`.
