# TigerLLM-9B as a C1 specialist — a second, independent experiment track

A parallel workstream, run on separate hardware, asking whether a **Bengali-native** model could beat
our 32B generalist on **C1** (culturally-situated Bangladeshi knowledge) — the band that is both our
weakest and the competition's official tie-breaker.

It produced three results, and the third is the one that matters:

| # | Approach | Result | Verdict |
|---|---|---|---|
| 1 | LoRA fine-tune on the synthetic C1 SFT set | C1 **0.691 → 0.610** (−0.08) | ❌ regressed |
| 2 | Threshold calibration on `P(faithful)` | 289/290 rows saturated at p≥0.99 or p<0.01 | ❌ dead end |
| 3 | **Retrieval at inference time, no training** | C1 **0.687 → ~0.78 honest** (in-sample best 0.826) | ✅ **the win** |

**Why this track is worth reading:** it reaches our headline conclusion — *retrieval beats fine-tuning
for culturally-situated Bengali* — **independently**, on a different model family (Gemma-3-12B rather
than Qwen3-32B), a different framework (LLaMA-Factory + DeepSpeed ZeRO-3 rather than Unsloth), and a
different evaluation surface. Two independent replications of the same finding is a much stronger claim
than one.

See [`../../MODELS.md`](../../MODELS.md) §7 for how this fits the wider model journey.

---

## 1. The fine-tune regressed

Setup was clean — Gemma-3-12B, DeepSpeed ZeRO-3 on 4 GPUs, r=16/α=32, lr 1e-4 cosine, 1 epoch
(563 steps), vision tower frozen, final `train_loss` 0.126. It still lost across **every** band:

| Subset | n | Base | LoRA ck-200 (0.36 ep) | LoRA 1 epoch |
|---|---|---|---|---|
| ALL | 299 | **0.7483** | 0.6414 | 0.6462 |
| Closed-book (C1 proxy) | 167 | **0.6913** | 0.5946 | 0.6101 |
| Grounded | 132 | **0.8231** | 0.7014 | 0.6890 |

**Root cause — reasoning collapse.** The SFT targets are decisive-only (`FINAL: 1`, no rationale). The
base model reasons and then concludes (mean output **185 characters**); the fine-tune emits **8
characters**. We trained away the step-by-step judging that made the base usable.

**It is not an over-training problem.** Checkpoint-200 (0.36 of an epoch) is *already* regressed — the
damage lands by around step 30. The cause is the **target format**, not the step count. Hyperparameter
tuning would not have saved it.

This is the same failure mode as our Qwen3-32B fine-tune, reached by a different route: in that run,
packing without response masking diluted the verdict signal; here, decisive-only targets destroyed the
reasoning. Both times, **what broke was the model's ability to reason before judging.**

## 2. Calibration was a dead end

If the base over-predicts "faithful" (70% when gold is 47%), maybe the threshold is just wrong? We pulled
`P(faithful)` from the logits at the `FINAL:` position. **100% of predictions are saturated** — 289 of 290
rows sit at p ≥ 0.99 or p < 0.01, with exactly **one** row in between. A CV-tuned threshold slightly
*hurt* (C1 0.6775 → 0.6705).

Of the closed-book rows it calls faithful at p ≥ 0.99, only **62% actually are**.

⇒ These are **confident knowledge errors, not calibration errors** — the same diagnosis our
self-consistency and white-box-probing experiments reached on the 32B judge. It also means this model
contributes **no usable soft score** to an ensemble from its logprobs.

## 3. Retrieval — the win

The diagnosis was already in the band split: the base is **+13 points better when handed evidence**
(grounded 0.823 vs closed-book 0.691). C1 *is* the closed-book band, so the model was judging
Bangladeshi facts from memory and being confidently wrong.

98 labelled closed-book rows overlap a retrieval-baked test file, giving a **paired** experiment — same
rows, same model, **only `CONTEXT` changes** across 11 configurations:

| config | macro-F1 | F1(halluc) | pred faithful | Δ vs null |
|---|---|---|---|---|
| union@6 | 0.8264 | 0.821 | 50/98 | +0.140 |
| retr_r@3 | 0.8261 | 0.817 | 52/98 | +0.139 |
| retr@5 | 0.8051 | 0.791 | 54/98 | +0.118 |
| union@3 | 0.8045 | 0.787 | 56/98 | +0.118 |
| retr@3 | 0.7938 | 0.773 | 57/98 | +0.107 |
| retr@8 | 0.7751 | 0.766 | 51/98 | +0.088 |
| retr_r@5 | 0.7641 | 0.747 | 54/98 | +0.077 |
| retr_r@1 | 0.7611 | 0.729 | 60/98 | +0.074 |
| retr_r@8 | 0.7442 | 0.731 | 52/98 | +0.057 |
| retr@1 | 0.7099 | 0.674 | 59/98 | +0.023 |
| **null (closed-book)** | **0.6868** | 0.613 | 70/98 (71%) | — |

*(gold faithful = 51/98 = 52%)*

**The honest reading, which is the point of this section:**

- **All 10/10 retrieval configs beat closed-book.** That unanimity — not any single cell — is the result.
- **Selection-CV** (config chosen on train folds only, scored held-out, 5 seeds) gives **0.7829, gain
  +0.096** against the winner's in-sample +0.140. **About a third of the apparent gain is selection
  noise, so the number to quote is ~0.78, not 0.83.**
- union@6 and retr_r@3 differ by **0.0003** — a coin flip at n=98. "Which config is best" is not
  answerable on this sample.
- Averaged over k, `retr` (0.771) ≈ `retr_r` (0.774) — **equivalent**. An earlier reading that `retr_r`
  was the better retriever was a single-cell artifact, and is corrected here.
- **k matters more than the retriever, and non-monotonically: k=3–5 is the sweet spot.** k=1 is too
  little evidence; k=8 *dilutes* it (retr_r@8 → 0.744) — the real passage gets buried. This independently
  reproduces the light-injection finding from the main system, where top-3 @ 500 chars beat top-8 @ 1200.
- The mechanism is coherent: hallucination-class F1 **+0.20**, and the faithful-bias self-corrects
  (71% → 53% against a gold rate of 52%) once the model can *see* the fact.
- **C1 + retrieval (0.826) lands exactly at the grounded-band level (0.823)** — retrieval converts the
  weak band into a grounded-quality judgement.
- Bootstrap 95% CI **[+0.025, +0.255]**, McNemar **p = 0.050**. Real, but **n=98 is underpowered**, and
  that CI is itself optimistic because the best cell was *selected* on this data.

---

## What is in here

| Path | Contents |
|---|---|
| [`lora_runs/RESULTS.md`](lora_runs/RESULTS.md) | the primary writeup — all three experiments, with statistics |
| [`HANDOFF.md`](HANDOFF.md) | the original team handoff: deployment recipe, budget analysis, traps |
| [`MODELS.txt`](MODELS.txt) | base-model provenance, the Gemma-3 architecture facts, the gated-repo trap |
| `lora_runs/*.py` | eval, calibration, retrieval-sweep and statistics scripts |
| `lora_runs/eval_results/*.json` | per-row outputs for every run |
| `lora_runs/tiger9b_c1_lora_v1/` | adapter configs, trainer state, loss curve (checkpoints 200/400/563) |
| `finetune_data/` | the synthetic C1 SFT set (17,998 / 1,998) + `DATA_README.md` + the generator |

**No model weights.** `*.safetensors` were excluded at source — the adapter is reproducible from the
base model plus `lora_runs/tiger_merge.yaml`, and in any case it is the **regressed** adapter, which
should not be deployed.

### Not included, deliberately

`competition_data/` and `eval_inputs/judge_input_test.json` from the original bundle are **omitted**:
they contain the competition's `test set.csv`, the organizer-labelled 299-row sample, and 2,516 test
rows with retrieval baked in. Redistributing competition data in a public repository is not something we
should do, and none of it is needed to read or audit the work above.

Consequence: the scripts here **cannot be re-run as-is** — they expect those files at the original
paths. They are included as evidence of method, not as a runnable pipeline. Every number they produced
is preserved in `lora_runs/eval_results/` and `RESULTS.md`.

---

## Base-model note

"TigerLLM-9B" is a **misnomer** — it is Gemma-3-12B (13.19B parameters including a SigLIP vision tower,
~23 GB in bf16), which is why training needed DeepSpeed ZeRO-3 sharding rather than fitting a 24 GB card.
Two traps documented in [`MODELS.txt`](MODELS.txt) cost this workstream real time: the `md-nishat-008/TigerLLM`
repo is **gated** (401) while `md-nishat-008/TigerLLM-9B-it` is not, and the vision tower must be frozen
for what is a text-only task.

The deployment path here is **GGUF + llama.cpp**, not vLLM — Gemma-3 on T4 hits the bf16 wall that
[`../../MODELS.md`](../../MODELS.md) §8 describes, and llama.cpp sidesteps it with its own compute path.
