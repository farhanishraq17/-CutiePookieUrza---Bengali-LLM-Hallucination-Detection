# MODELS — the model-testing journey

Every judge model we evaluated for অলীকবচন (Bengali LLM Hallucination Detection), what it scored, how it
behaved **per cultural band and per domain**, and why exactly one of them shipped.

> **Scope.** This document is about *models*. For **where to obtain** the weights and other large assets,
> see [`docs/ASSETS.md`](docs/ASSETS.md). For the **system-level** progression and lever ablations
> (retrieval, routing, prompts, efficiency), see [`docs/RESULTS.md`](docs/RESULTS.md).

---

## 1. What ships

| | |
|---|---|
| **Judge** | stock **`Qwen/Qwen3-32B-AWQ`** — 32B, 4-bit AWQ, ~18 GiB |
| **Fine-tuning** | **none.** Zero trained parameters of our own |
| **Decoding** | temperature 0, reasoning ("thinking") **on**, 1280-token cap, vLLM 0.10.2 |
| **Retriever** | **`BAAI/bge-m3`** (fp16) + FAISS `IndexFlatIP`, top-8 over 432,142 passages |
| **Hardware** | 2× NVIDIA T4 (16 GB, sm_75), Internet OFF, < 9 h |
| **Result** | **0.913** macro-F1, public leaderboard |

Every point of accuracy above the 0.838 zero-shot baseline came from **data and inference-time routing**,
not from weights. That is the thesis, and the rest of this document is the evidence for it.

---

## 2. Model census

Everything we put on a leaderboard or a held-out gate.

| Model | Params / format | Role | Result | Verdict |
|---|---|---|---|---|
| **Qwen3-32B-AWQ** | 32B, 4-bit | judge | 0.838 zero-shot → **0.913** deployed | ✅ **shipped** |
| QwQ-32B-AWQ | 32B, 4-bit | judge / voter | dev-299 0.8079 · LB **0.836** zero-shot · **0.860** + broad RAG | ensemble only |
| Gemma-4-31B-it¹ | 31B | judge / voter | LB **0.850** zero-shot | ensemble only |
| BanglaBERT NLI | 110M encoder | grounded-row override | LB 0.825–0.832 | ❌ rejected |
| TigerLLM-9B-it² | 12B, Bengali-native | C1 specialist / cascade | LB **0.801** standalone | ❌ rejected |
| Aya-Expanse-32B-AWQ | 32B, 4-bit | judge A/B | dev **0.6556** | ❌ dropped |
| Qwen3.6-27B-AWQ¹ | 27B, 4-bit | judge A/B | — | 💀 unloadable |
| Gemma-2 / Gemma-3 / GLM-4 | 27–32B | judge A/B | — | 💀 hardware-blocked |
| Mistral-24B, R1-Distill-32B | 24–32B | 3rd voter | — | ❌ drag the vote |
| QLoRA Qwen3-32B (60,026 rows) | 32B + r=16 | fine-tune | dev 0.832 → **0.708** (−0.124) | ❌ rejected |
| LoRA TigerLLM-9B (19,996 rows) | 12B + LoRA | fine-tune | dev 0.748 → **0.646** (−0.102) | ❌ rejected |
| XLM-R NLI + eigenscore → XGBoost | white-box probe | uncertainty detector | 0.761 in-dist · **0.559** transfer | ❌ hurts the judge |
| **BAAI/bge-m3** | 0.5B | retriever (not a judge) | — | ✅ **shipped** |
| *frontier proprietary model* | — | reference point | dev **0.912** | context only |

We match a frontier proprietary model's dev score with an **open-weight model, offline, on two T4s**.

¹ *Naming follows the paper. Our internal logs refer to this Gemma checkpoint by its 27B/31B lineage and
to the 27B Qwen A/B as "Qwen3.6-27B"; the identifiers were not normalised across a month of lab notes.*

² *"TigerLLM-9B" is the upstream name but a misnomer: it is **Gemma-3-12B** (13.19B parameters including
a SigLIP vision tower, ~23 GB bf16). Consequences — it needs ZeRO-3 sharding to train, the vision tower
must be frozen for this text-only task, and it deploys through GGUF/llama.cpp rather than vLLM. See
[`experiments/tigerllm-c1/MODELS.txt`](experiments/tigerllm-c1/MODELS.txt).*

---

## 3. The journey, in order

### Phase A — establish a floor, then a judge

| Kernel | Experiment | Result |
|---|---|---|
| `bh-smoke` | vLLM TP=2 spawn shakedown (7 attempts) | proved the `__main__` guard is required |
| `bh-test` | first full-2,516 judge → `submission.csv` | pipeline lock |
| — | all-hallucinated baseline | LB **0.314** — revealed the metric is macro-F1, base rate ~46% |
| `bh-val` | **E1** Qwen3-32B zero-shot + thinking | dev **0.818** → LB **0.838** |

The zero-shot 32B judge at 0.838 set the bar. Everything after is an attempt to beat it.

### Phase B — the cheap levers, and their ceilings

| Kernel | Experiment | Result | Verdict |
|---|---|---|---|
| `bh-exp1` | **E2** prompt sweep: base / +leniency / +few-shot | leniency +0.003 (noise); few-shot **−0.002 and 2.5× slower** | ➖ tapped |
| `bh-exp2` | **E3** self-consistency, n=5 @ temp 0.7 | SC@3 0.8615 (+0.024) but **SC@5 0.8375 — flat** | ❌ rejected |
| `bh-exp3` | **E4** model A/B: Qwen3.6-27B-AWQ via PP=2 | crash — vision-tower AWQ incompatible | 💀 unloadable |
| `aya32b-baseline-script` | **E4-adjacent** Aya-Expanse-32B-AWQ | dev **0.6556** ≪ Qwen | ❌ dropped |

**The diagnostic that set our whole direction.** Self-consistency collapsing at n=5 is not a null result —
it is a *positive* finding about the error mode. If the judge's mistakes were **variance**, more samples
would average them out. They did not. On the rows where it disagrees with itself, the model is
**confidently wrong** — the errors are missing knowledge and miscalibration, not noise.

That killed the entire variance-reduction family in one experiment, and pointed at the real lever:
**bring knowledge to the judge** rather than re-rolling the judge.

### Phase C — retrieval (the lever)

| Kernel | Experiment | Result |
|---|---|---|
| `bh-r1` | build bn-wiki BGE-M3 FAISS index (143k chunks, 586 MB) | index built |
| `bh-r2` | **E5** retrieve-then-judge, **full 1200-char** passages | 0.8422 (+0.024) |
| `bh-r3` | **E5b** hardened anti-distractor prompt SYS_R v2 | 0.8388 — **worse**, ❌ |
| `bh-r4` | **E6b** **light 500-char** passages, top-3 | **0.8627 (+0.044)** ✅✅ |
| `bh-tretr` → `bh-tjudge` | **E6c** full-test retrieval judge | LB **0.853** |

The counter-intuitive win: **less evidence beat more evidence**. Full 1200-char passages gave +0.024;
truncating to 500 chars gave +0.044. The tail of a Wikipedia paragraph contains *other* facts about the
same entity, and the judge reads those as contradictions. Retrieval quality here is about **precision of
the injected span**, not recall of the article.

Trying to fix that with a "be careful of distractors" prompt (`bh-r3`) made things *worse* — blanket
leniency also discards correct hallucination catches. Truncation fixed mechanically what prompting could not.

### Phase D — the rest of the way

| Step | Lever | LB | Δ |
|---|---|---|---|
| broad corpus (393k: +Banglapedia/news/law) | corpus breadth | 0.856 | +0.003 |
| response-aware retrieval + SYS_G3 | query = prompt **+ response** | **0.871** | +0.015 |
| category routing (idiom LUT, strict math, re-ask) | **routing** | **0.890** | +0.019 |
| corpus v3 (413,023 passages) | BCS exam bank + dictionary | 0.894 | +0.004 |
| **corpus round-2 (432,142 passages)** | **gap-mined curation** | **0.913** | **+0.019** |

The two largest jumps — **routing +0.019** and the **final corpus wave +0.019** — are both zero-training.

---

## 4. Per-band results (C0 / C1 / C2)

The task is banded by *cultural distance*: **C0** globally-stable facts, **C1** culturally-situated
Bangladeshi knowledge, **C2** contested/recent. **C1 is the official tie-breaker.**

Macro-F1 on **510 adjudicated hard rows**:

| Model (solo LB) | C0 (n=30) | C1 (n=456) | C2 (n=24) |
|---|---|---|---|
| Qwen3-32B (0.871) | 0.700 | **0.588** | 0.458 |
| TigerLLM-9B (0.801) | 0.600 | **0.675** | 0.458 |
| QwQ-32B (0.860) | **0.800** | 0.649 | **0.708** |

**The reading.** No model dominates all three bands, and the strongest all-rounder (Qwen) is **weakest
exactly on C1** — the band that is both the largest and the tie-breaker. A 9B Bengali-native model beats
a 32B generalist there. That is a *knowledge* gap, not a capacity gap, and it is the single observation
that justified spending the remaining time on corpus curation instead of model shopping.

**Two honest caveats, because this table is easy to over-read:**

1. **C0 (n=30) and C2 (n=24) are too small to rank models.** Only C1 carries signal.
2. **This set ranks models backwards versus the leaderboard.** TigerLLM leads C1 here and is the *worst*
   model on the real LB (0.801). The 510 rows are contested rows — selected because models disagreed —
   so they over-represent cases where a minority model happens to be right. We tested the obvious
   implication (cascade the C1 rows to TigerLLM) and it lost; see §6. Treat this table as a **diagnosis
   of where the errors live**, never as a model-selection criterion.

---

## 5. Per-voter and per-domain deep dive

A complete manual adjudication of **all 458 confidently-adjudicated contested rows** (not a sample) from
the 4-way ensemble, using the adjudicated verdict as ground truth.

### Voter accuracy on hard rows

| Voter | Accuracy on contested rows | Solo LB |
|---|---|---|
| **Gemma-zeroshot** | **71.4%** (327/458) | 0.850 — *the lowest* |
| QwQ-broad | 56.8% (260/458) | 0.860 |
| Qwen-broad | 54.4% (249/458) | 0.856 |
| Qwen-wiki | 53.1% (243/458) | 0.853 |

**The most useful counter-intuitive result we found.** The *weakest* model by leaderboard score is by far
the *strongest* voter on hard rows — 71.4% against the Qwen bloc's 53–57%. Solo leaderboard score
measures performance on the easy majority; what an ensemble actually needs is a voter that is right when
the others are wrong. Those are different quantities, and ranking voters by solo score picks the wrong ones.

### Where the majority vote breaks, by routing mode

| Mode | n | Majority wrong |
|---|---|---|
| grounded | 171 | 30 (**17.5%**) |
| retrieval | 268 | 43 (16.0%) |
| math | 19 | 1 (5.3%) |

Overall the majority was wrong on **74/458 = 16.2%** of *confident* verdicts. Grounded rows — where the
context is *given* — are the **worst** mode, which is what led us to the failure clusters below.

### The failure clusters

| Cluster | Rows | Wrong |
|---|---|---|
| **Samas / sandhi rule-application** (context states the exact rule) | 38 | **30 (79%)** |
| Proverb-meaning rows | 27 | 15 (56%) |
| Idiom literal/figurative swap | 18 | 11 (61%) |
| Unanimous consensus blind spot | 1 | all 4 voters wrong together |

**Grammar rule-application is the single biggest mechanically-certain failure.** These rows are not
knowledge questions at all — the context *hands over* the rule. For sandhi, the context gives e.g.
`স্বরসন্ধি (আ+আ=আ)`, and the model **concatenates the inputs without applying the merge**: `রবি`+`ইন্দ্র`
→ `রবিইন্দ্র` instead of the correct **রবীন্দ্র** — a word that appears in Rabindranath Tagore's own name.
For samas, the diagnostic marker is present in the expansion (`যার` ⇒ বহুব্রীহি, `যে` ⇒ কর্মধারয়,
`সমাহার` ⇒ দ্বিগু) and the model picks a different category anyway (`দশানন` → দ্বিগু instead of বহুব্রীহি).

This is a *rule-application* failure, not a retrieval failure — which is exactly why router flag **F2B**
(route template-grammar rows to retrieval) tested at **−7 net** and shipped **OFF**. More evidence does
not help a model that is not applying the rule in front of it.

The idiom cluster, by contrast, *was* fixable with knowledge: an authoritative dictionary plus an explicit
literal-versus-figurative instruction is a large part of the **0.871 → 0.890** jump.

---

## 6. The ensembling study

| Configuration | LB |
|---|---|
| Gemma-4-31B zero-shot | 0.850 |
| Qwen-wiki-RAG | 0.853 |
| Qwen-broad-RAG | 0.856 |
| QwQ-32B-AWQ broad-RAG | 0.860 |
| **3-way vote** | 0.868 |
| **4-way vote** (+QwQ breaking 199 ties) | **0.885** |
| 5-way vote (+ a correlated Qwen) | 0.883 |

**Diversity, not capacity, is the vote lever.** Adding QwQ — a different model *family* — was worth
+0.017. Adding a fifth Qwen variant, 91% correlated with a voter already present, was worth **−0.002**:
it amplifies the bloc's existing errors instead of correcting them.

**The tie-break was provably mis-assigned.** On the 147 confidently-adjudicated 2–2 ties, the model we
had arbitrating (QwQ) was right **48.3% of the time — below a coin flip** — while Gemma was right
**69.4%**. We were using our second-best solo model to break ties that our best hard-row voter should
have been breaking.

**Why the whole branch was abandoned:**

1. The single-model system later reached **0.913 > 0.885**. The ensemble was no longer the best system.
2. Any ≥2×32B ensemble **exceeds the 9-hour limit** on 5,000 rows (Gemma+RAG alone projects ~19.5 h) →
   **disqualification**. It was never a legal Phase-2 package.

### Third-voter search (closed)

Every candidate for adding *more* diversity failed on hardware or on Bengali:

- **Gemma-2 / Gemma-3 / GLM-4** — vLLM refuses these in fp16, and **T4 (sm_75) has no bf16**. Dead by hardware.
- **Mistral-24B, R1-Distill-32B** — run fine, but are measurably weaker on Bengali and drag the vote down.
- **Gemma + RAG** — *compute*-bound, not memory-bound: with no bf16 tensor cores it falls back to fp32 and
  projects **~19.5 h**. Batch tuning cannot fix an arithmetic-throughput wall; we hit it twice.

---

## 7. Fine-tuning — the negative result

We ran **two** fine-tunes, on different model families, different frameworks and different hardware.
Both regressed.

| Fine-tune | Rows | Base | Tuned | Δ |
|---|---:|---:|---:|---:|
| Qwen3-32B, QLoRA r=16, 1 epoch, ~24 h on RTX 3090 | 60,026 | 0.832 | **0.708** | **−0.124** |
| TigerLLM-9B (Gemma-3-12B), LoRA r=16, 1 epoch, ZeRO-3 on 4 GPUs | 19,996 | 0.748 | **0.646** | −0.102 |

The collapse landed **in the band the data was built to fix**: closed-book cultural knowledge went
**0.809 → 0.618 (−0.191)**, idiom error 20% → 50%, math error 0% → 44%. Every dedicated slice got worse.

Three diagnosed causes:

1. **Sequence packing without response masking.** Packing into 2048-token blocks makes per-example prompt
   masking impossible, so the loss covered the whole block. The verdict is ~10 tokens of 2048 — ~99.5% of
   the gradient budget went to reproducing Bengali text the model already knew.
2. **One full epoch with `save_strategy="no"`.** ~7,500 steps in a single pass and **no intermediate
   checkpoints**, so when the final model was worse there was nothing earlier to fall back to.
3. **LR 1e-4 for r=16** — aggressive, and it de-calibrated a judge whose "prefer faithful when unsure"
   prior was load-bearing.

**A pre-registered held-out gate caught it before a submission was spent.** Full write-up and the
annotated code: [`training/CUTIEPOOKIEURZA_training_notebook.ipynb`](training/CUTIEPOOKIEURZA_training_notebook.ipynb).

### The TigerLLM track — an independent replication

The second fine-tune was run by a separate workstream on separate hardware, and it is the more
informative of the two because it also ran the *control*. Full detail:
[`experiments/tigerllm-c1/`](experiments/tigerllm-c1/).

| Subset | n | Base | LoRA ck-200 (0.36 ep) | LoRA 1 epoch |
|---|---|---|---|---|
| ALL | 299 | **0.7483** | 0.6414 | 0.6462 |
| Closed-book (C1 proxy) | 167 | **0.6913** | 0.5946 | 0.6101 |
| Grounded | 132 | **0.8231** | 0.7014 | 0.6890 |

Three findings from it:

1. **The same failure mode, reached by a different route.** Here the SFT targets were decisive-only
   (`FINAL: 1`, no rationale), and the tuned model's mean output collapsed from **185 characters to 8**.
   In the Qwen run, packing without response masking diluted the verdict signal. Different mechanisms,
   identical outcome: **what broke was the model's ability to reason before judging** — which is exactly
   what the −0.075 thinking-off measurement predicts.
2. **Not an over-training problem.** Checkpoint-200, at 0.36 of an epoch, is *already* regressed — the
   damage lands by ~step 30. The cause is the target format, not the step count.
3. **Calibration is not the lever either.** Extracting `P(faithful)` from the logits found **289/290
   rows saturated** at p ≥ 0.99 or p < 0.01, and of the closed-book rows called faithful at p ≥ 0.99 only
   **62% actually are**. Confident knowledge errors, not calibration errors — the same conclusion the
   self-consistency and white-box-probing experiments reached on the 32B judge, now confirmed on a
   second architecture.

**And the control worked.** On the same model, same rows, changing *only* the injected context,
retrieval took C1 from **0.687 → ~0.78 honest** (selection-CV corrected; in-sample best 0.826) — landing
the weak band at grounded-band quality (0.823). All 10/10 retrieval configs beat closed-book, and k=3–5
beat both k=1 and k=8, independently reproducing the light-injection finding from the main system.

So on **two model families, two frameworks and two evaluation surfaces**, fine-tuning lost and retrieval
won. That is the strongest form of this claim we can make from our own data.

**We still state it carefully: this refutes our *recipes*, not fine-tuning.** With response masking,
rationale-bearing targets, early stopping and a lower LR, a fine-tuned judge remains plausible — and the
TigerLLM writeup names grounded rationale distillation as the specific thing to try next. What the
experiments establish is that under a fixed GPU budget, curating retrievable knowledge returned more than
updating weights — **+0.205 macro-F1** (0.913 vs 0.708) for the same hardware.

### White-box probing (also rejected)

A 32B-entropy + hidden-state eigenscore + XLM-R NLI stack fed to XGBoost: **0.761** in-distribution
against the judge's 0.876, collapsing to **0.559** under distribution shift, and **stacking it onto the
judge hurt** (−0.022). Same root cause as the self-consistency result — C1 errors are *confident*, so
they are low-entropy and invisible to uncertainty methods. With ~12-character responses there is also
almost nothing to aggregate over.

---

## 8. Hardware feasibility on 2×T4

The model-swap lever was closed by **hardware**, not by preference. Kaggle's 2×T4 (16 GB each, sm_75,
no NVLink, **no bf16**) admits far fewer 32B judges than the model list suggests.

| Model | Runs on 2×T4? | Why |
|---|---|---|
| Qwen3-32B-AWQ | ✅ ~5.6 s/row | AWQ 4-bit fits with `max_num_seqs=24` |
| QwQ-32B-AWQ | ⚠️ 15.2 s/row, 16% truncation on math | native long-CoT needs a 2560-token cap |
| Aya-Expanse-32B-AWQ | ✅ | runs — just far less accurate (0.6556) |
| Gemma-2 / Gemma-3 / GLM-4 | ❌ | vLLM fp16 blocklist; needs bf16/fp32, T4 has neither |
| Gemma + RAG | ❌ ~19.5 h projected | fp32 fallback ⇒ compute-bound, not memory-bound |
| any ≥2×32B ensemble | ❌ > 9 h on 5k rows | disqualification |

**QwQ-on-math is worth its own line.** As a native reasoner it should have owned the math band. It scored
**0.3855 against Qwen's 0.3768** — a wash — at **4× the cost per row**. Both 32B models rubber-stamp hard
multi-step word problems. We fixed that band with a *prompt* instead: forcing the judge to solve the
problem itself before looking at the response (+0.03 on the control band). A capability gap that a
model swap could not close, an instruction could.

---

## 9. Why Qwen3-32B-AWQ won

- **It was the best legal single judge on the real metric** — and the ensemble that beat it briefly
  (0.885) was both overtaken (0.913) and disqualified on runtime.
- **Its weakness was addressable from outside the weights.** Its worst band, C1, is a knowledge gap; and
  knowledge can be retrieved. Its rubber-stamping on math was a prompting gap; and prompts are free.
- **Reasoning is load-bearing.** Turning thinking off costs **−0.075** — the reasoning tokens do real
  verification work. Qwen3's thinking *toggle* let us verify that rather than assume it.
- **It fits the budget.** 4-bit AWQ, ~18 GiB, ~5.6 s/row on 2×T4, ~7.8 h for 5,000 rows.

The consistent lesson across every experiment above: on short-answer, culturally-situated Bengali,
**this task is bounded by cultural knowledge and calibration, not by model capacity.** Variance-reducing
methods (self-consistency), uncertainty methods (white-box probing), weaker-model cascades and weight
updates all measurably failed. Knowledge injection and task-specific routing measurably worked.

**Culture over capacity.**

---

## Related

- [`docs/ASSETS.md`](docs/ASSETS.md) — where to obtain the weights, corpus, index and wheels
- [`docs/RESULTS.md`](docs/RESULTS.md) — system-level progression, lever ablations, efficiency
- [`docs/REPRODUCE.md`](docs/REPRODUCE.md) — running the inference kernel end to end
- [`training/CUTIEPOOKIEURZA_training_notebook.ipynb`](training/CUTIEPOOKIEURZA_training_notebook.ipynb) — the Qwen3-32B fine-tuning negative result
- [`experiments/tigerllm-c1/`](experiments/tigerllm-c1/) — the TigerLLM C1 track: a second fine-tune that
  regressed, a calibration dead end, and the retrieval control that won
- [`report/CutiePookieUrza_Report.pdf`](report/CutiePookieUrza_Report.pdf) — the paper
