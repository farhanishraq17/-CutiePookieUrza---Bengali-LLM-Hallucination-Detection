# TigerLLM-9B-it LoRA (C1 Bengali hallucination judge) — run results

Date: 2026-07-16   Node: grn084 (4x RTX PRO 4000 Blackwell)   Env: conda `llamafactory`
(torch 2.12.1+cu130, transformers 5.6.0, LLaMA-Factory 0.9.6, DeepSpeed ZeRO-3, sdpa attn)

## Base model
md-nishat-008/TigerLLM-9B-it  (ungated; actually Gemma-3-12B, ~23GB, SigLIP vision tower frozen)

## LoRA config
r=16, alpha=32, dropout=0.05; targets q,k,v,o,gate,up,down on all 48 LM layers (vision frozen);
lr 1e-4 cosine, 5% warmup; 1 epoch (563 steps), eff batch 32; bf16; cutoff 1024.
Trainable: 65.5M params (0.53%). Final mean train_loss 0.126 (loss hit ~0.09 by step 30).

## Eval — macro-F1 on the 299 organizer-labelled rows (competition_data/dataset samples.json)
Greedy decode, same SFT prompt format, verdict = last "FINAL: {0,1}".

| Subset               | n   | BASE   | LoRA ck-200 (0.36ep) | LoRA 1-epoch |
|----------------------|-----|--------|----------------------|--------------|
| ALL                  | 299 | 0.7483 | 0.6414               | 0.6462       |
| CLOSED-BOOK (C1 proxy)| 167 | 0.6913 | 0.5946               | 0.6101       |
| GROUNDED             | 132 | 0.8231 | 0.7014               | 0.6890       |

Base closed-book (0.691) ~= MODELS.txt's reported C1 baseline (0.675) -> methodology validated.

## Outcome: the LoRA REGRESSED vs base across every band.
Root cause (diagnosed):
1. Reasoning collapse. Base reasons then concludes (mean output 185 chars); the fine-tune
   outputs "FINAL: 1" only (mean 8 chars). The decisive-only SFT targets destroyed the
   step-by-step judging that made the base usable. (MODELS.txt sec4/sec7 warned exactly this.)
2. Worse faithful-bias. Closed-book pred=1 rate 70% -> 78%; hallucination-class F1
   0.638 -> 0.512. It now misses more hallucinations.
3. Not an overfit/epoch issue: ck-200 (0.36 ep) is already regressed => the damage is the
   TARGET FORMAT + naive synthetic labels, not the number of steps.

## Recommendation
- Do NOT deploy this adapter as the C1 voter; base TigerLLM-9B-it is the stronger judge here.
- The fix MODELS.txt sec7 calls the "single biggest quality upgrade": regenerate targets as
  brief RATIONALE + FINAL (distil from a strong teacher) and re-run SFT. Hyperparameter
  changes alone will not help.

## Artifacts (this dir)
- tiger9b_c1_lora_v1/            LoRA adapter (final + checkpoint-200/400/563)
- tiger9b_c1_merged/            merged fp16/bf16 model (deployable, but see outcome above)
- eval_results/{base,tiger_lora,tiger_lora_ck200}.json   full per-row predictions
- tiger_lora.yaml, ds_z3_nooffload.json, dataset_info.json, eval_macro_f1.py   configs+eval

---

# Follow-up: how to actually improve the C1 number (2026-07-16)

## 1. Threshold calibration — DEAD END (measured, not assumed)
Extracted P(faithful) from the logits at the `FINAL:` position (model still reasons first).
**100% of predictions are saturated**: 289/290 rows sit at p>=0.99 or p<0.01 — exactly ONE row
lands in between. There is no probability mass to threshold. CV-tuned threshold *hurt* slightly
(C1 0.6775 -> 0.6705); even the optimistic in-sample-best threshold matched the default exactly.
Of the 112 closed-book rows it calls faithful at p>=0.99, only **62% actually are** => these are
CONFIDENT KNOWLEDGE ERRORS, not calibration errors. Corollary: logprobs give the ensemble no
usable soft score from this model. (scripts: score_pfaithful.py, calibrate.py, check_sat.py)

## 2. Retrieval for the C1 band — THE WIN (+0.14 macro-F1)
Diagnosis: base is +13 pts better when handed evidence (grounded 0.823 vs closed-book 0.691).
The C1 band is closed-book, so the model judges Bangladeshi facts from memory and is confidently
wrong. But `eval_inputs/judge_input_test.json` already carries top-8 retrieved passages (`retr`,
`retr_r`) from the 414k corpus, and **189/299 labelled rows overlap it — 98 of them closed-book**.
=> paired experiment on those 98 rows (baseline subset macro-F1 0.6868 ~= full closed-book 0.691,
so the subset is representative). Same rows, same model, only CONTEXT changes:

| Condition                | macro-F1 | acc   | F1(halluc) | pred faithful |
|--------------------------|----------|-------|------------|---------------|
| baseline (context=[NULL])| 0.6868   | 0.704 | 0.613      | 70/98 (71%)   |
| RAG top-3 `retr`         | 0.7938   | 0.796 | 0.773      | 57/98 (58%)   |
| **RAG top-3 `retr_r`**   | **0.8261**| 0.827| **0.817**  | 52/98 (53%)   |
| (gold)                   |          |       |            | 51/98 (52%)   |

`retr_r`: delta **+0.1392**, fixed 22 / broke 10, bootstrap 95% CI **[+0.023, +0.256]**
(P(delta>0)=0.991), McNemar exact p=0.050. `retr` replicates independently at +0.107.
Mechanism is coherent: hallucination-class F1 +0.20, and the faithful-bias self-corrects
(71% -> 53% vs gold 52%) once the model can SEE the fact.
**C1+retrieval (0.826) lands exactly at the grounded-band level (0.823)** — i.e. retrieval turns
the weak C1 band into a grounded-quality judgement. vs the number to beat (0.675): **+0.15**.
(script: rag_c1_experiment.py, rag_stats.py; results in eval_results/rag_c1_retr*.json)

## Recommendation (ranked)
1. **Serve the C1 voter WITH retrieval** (`retr_r` top-3), not closed-book. Biggest, cheapest win;
   the retrieval pipeline already exists (it built judge_input_test.json). 0.675 -> ~0.83.
2. Confirm on more labelled rows (the 510 disagreement_dev.json) — n=98 gives p~=0.05, real but
   underpowered. Also sweep topk (3 vs 5/8) and retr vs retr_r on the larger set.
3. Only then consider rationale-distilled SFT (MODELS.txt sec7) — and distil it **grounded**
   (rationale conditioned on retrieved passages), so it teaches evidence-use, not fact-memorisation.
4. Do NOT pursue: threshold calibration (no headroom), or decisive-target SFT (regresses, see above).

## 3. Retrieval config sweep (11 configs, same 98 C1 rows, one model load)

| config    | macro-F1 | acc   | F1(halluc) | pred faithful | delta vs null |
|-----------|----------|-------|------------|---------------|---------------|
| union@6   | 0.8264   | 0.827 | 0.821      | 50/98         | +0.1395       |
| retr_r@3  | 0.8261   | 0.827 | 0.817      | 52/98         | +0.1392       |
| retr@5    | 0.8051   | 0.806 | 0.791      | 54/98         | +0.1183       |
| union@3   | 0.8045   | 0.806 | 0.787      | 56/98         | +0.1176       |
| retr@3    | 0.7938   | 0.796 | 0.773      | 57/98         | +0.1069       |
| retr@8    | 0.7751   | 0.776 | 0.766      | 51/98         | +0.0883       |
| retr_r@5  | 0.7641   | 0.765 | 0.747      | 54/98         | +0.0773       |
| retr_r@1  | 0.7611   | 0.765 | 0.729      | 60/98         | +0.0743       |
| retr_r@8  | 0.7442   | 0.745 | 0.731      | 52/98         | +0.0574       |
| retr@1    | 0.7099   | 0.714 | 0.674      | 59/98         | +0.0231       |
| null      | 0.6868   | 0.704 | 0.613      | 70/98         |  0.0000       |
(gold faithful = 51/98 = 52%)

### Honest reading (selection bias corrected)
- **ALL 10/10 retrieval configs beat closed-book** (+0.023 .. +0.140). THAT is the robust result.
- **Selection-CV** (config picked on train folds only, scored on held-out folds; 5 seeds):
  **honest macro-F1 = 0.7829, honest gain = +0.0961** — vs the winner's in-sample +0.1395.
  So ~1/3 of the apparent gain is selection noise. **Quote ~0.78, not 0.83.**
- union@6 (0.8264) vs retr_r@3 (0.8261) differ by **0.0003** => a coin flip at n=98. "Which config
  is best" is NOT answerable on this sample; don't over-tune it.
- **CORRECTION to sec2:** averaged over k, `retr`=0.7710 vs `retr_r`=0.7739 — **equivalent**. The
  earlier "retr_r is the better retriever (+0.139 vs +0.107)" was a single-cell artifact. (The
  union mean 0.8154 is confounded: union was only run at mid-k=3,6, while retr/retr_r means include
  the weak k=1 and k=8 cells. Union is not demonstrably better than retr_r.)
- **k matters more than the retriever, non-monotonically: k=3-5 is the sweet spot**; k=1 gives too
  little evidence, k=8 dilutes it (retr_r@8 drops to 0.744). Consistent with the fact getting buried.
- Best single config union@6 vs null: bootstrap 95% CI [+0.025,+0.255], McNemar p=0.050 — but that
  CI is itself optimistic because union@6 was *selected* on this data. Trust the +0.096.

### Bottom line
C1 closed-book 0.687 -> **~0.78 honest with retrieval** (in-sample best ~0.83); vs the 0.675 target
that is **~+0.11 honest**. Compare: the decisive-target LoRA scored **-0.08**. Retrieval wins, and it
needs no training. Commit to k=3-5 (retr_r@3 or union@6) a priori rather than tuning on n=98, and
confirm on disagreement_dev.json (NOT on disk — ask Ishraq; nor is the 414k corpus, so the other 69
closed-book labelled rows can't be retrieved for locally).
