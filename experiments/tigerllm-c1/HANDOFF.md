# TigerLLM-9B as a C1 judge — handoff (UPDATED 2026-07-16 with experimental results)

**Goal (unchanged):** a better **C1 specialist** (culturally-situated Bangladeshi facts) for our
Bengali hallucination-detection ensemble.

> ### STATUS CHANGE — read before you burn GPU hours
> The original plan in this file was "LoRA fine-tune TigerLLM-9B on `finetune_data/`". **We ran it.
> It made the judge WORSE** (C1 0.691 → 0.610). What actually works is **retrieval at inference
> time — no fine-tuning at all** (C1 0.691 → **~0.78 honest**). And it is **cheaper to deploy**,
> because it uses the stock base GGUF: no merge, no convert, no quantize.
> Full writeup + scripts: [`lora_runs/RESULTS.md`](lora_runs/RESULTS.md).

**Still read [`MODELS.txt`](MODELS.txt)** for the model links and the gated-repo trap. Its §2/§3/§4
still hold. **§5 (LoRA recipe) and §7 (SFT advice) are superseded** by the results below.

---

## TL;DR — what we measured (299 organizer-labelled rows, bf16)

| Method | ALL | **Closed-book (C1)** | Grounded |
|---|---|---|---|
| Tiger base, as-is | 0.748 | **0.691** | 0.823 |
| **Tiger base + retrieval** ✅ | — | **~0.78 honest** (0.83 in-sample best) | — |
| Tiger + LoRA, 1 epoch (decisive targets) ❌ | 0.646 | **0.610** | 0.689 |
| Tiger + LoRA, ckpt-200 (0.36 ep) ❌ | 0.641 | **0.595** | 0.701 |

Our base C1 measurement (0.691) reproduces MODELS.txt's reported 0.675 baseline, so the
"closed-book subset = C1 proxy" split is validated. **Retrieval beats the 0.675 target by ~+0.11
honest. LoRA lost 0.08.**

---

## What's in here

| Folder | Contents |
|---|---|
| `MODELS.txt` | Model links + the gated-repo trap. §5/§7 superseded — see below. |
| `competition_data/` | `test set.csv` (2,516 unlabelled), `sample submission.csv`, `dataset samples.json` (**299 rows WITH labels** — the real validation set) |
| `finetune_data/` | The SFT set (17,998/1,998). **Training on it as-is regresses the judge** — see below. |
| `eval_inputs/` | `judge_input_test.json` — 2,516 test rows with top-8 retrieved passages (`retr`, `retr_r`) baked in. **This is now the main asset, not just an eval input.** |
| `lora_runs/` | **NEW.** All experiments: `RESULTS.md` (full writeup), adapter + merged model, eval/sweep/stats scripts, per-row outputs in `eval_results/`. |

## The task in one paragraph

Given a Bengali question (`prompt_bn`), an optional context passage (`context`, the literal string
`[NULL]` 46% of the time), and an answer (`response_bn`), decide **faithful (1)** or
**hallucinated (0)**. Metric is **macro-F1**. It is a *judge*, not a generator.

---

## What we tried, and what happened

### 1. LoRA on `finetune_data/` — REGRESSED (don't repeat)
Setup was sound (Gemma-3-12B, DeepSpeed ZeRO-3 on 4 GPUs, r=16/α=32, lr 1e-4 cosine, 1 epoch,
vision tower frozen, clean run, train_loss 0.126). It still lost 0.08 macro-F1 on C1. Why:

- **Reasoning collapse.** The SFT targets are decisive-only (`FINAL: 1`, no rationale). The base
  model *reasons then concludes* (mean output **185 chars**); the fine-tune emits **8 chars**. We
  trained away the step-by-step judging that made the base usable. MODELS.txt §4/§7 warned exactly
  this — it is real, and it is the whole story.
- **Worse faithful-bias.** Closed-book pred=1 rate 70% → 78%; hallucination-class F1 0.638 → 0.512.
- **Not fixable with hyperparameters.** ckpt-200 (0.36 epoch) is *already* regressed — the damage
  lands by ~step 30. It is the **target format + naive synthetic labels**, not the step count.

### 2. Threshold calibration — DEAD END
The base looks miscalibrated (predicts faithful 70% when gold is 47%), so we pulled P(faithful) from
the logits at the `FINAL:` position. **100% of predictions are saturated**: 289/290 rows at p≥0.99
or p<0.01, exactly ONE in between. Nothing to threshold — a CV-tuned threshold slightly *hurt*. Of
the closed-book rows it calls faithful at p≥0.99, only **62% actually are**.
⇒ These are **confident knowledge errors, not calibration errors**, and **this model gives the
ensemble no usable soft score from logprobs** (use self-consistency vote-fractions if you need one).

### 3. Retrieval for the C1 band — THE WIN ✅
The diagnosis was in our own band split: base is **+13 pts better when handed evidence** (grounded
0.823 vs closed-book 0.691). C1 *is* the closed-book band — the model judges Bangladeshi facts from
memory and is confidently wrong. `judge_input_test.json` already carries retrieved passages, and
**189/299 labelled rows overlap it — 98 closed-book** ⇒ a paired experiment (that subset's baseline,
0.687, matches the full closed-book 0.691, so it is representative).

Same rows, same model, **only `CONTEXT` changes** (11 configs):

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
| **null** | **0.6868** | 0.613 | 70/98 (71%) | — |

*(gold faithful = 51/98 = 52%)*

**Honest reading — this bit matters:**
- **ALL 10/10 retrieval configs beat closed-book.** That unanimity, not any single cell, is the result.
- **Selection-CV** (config picked on train folds only, scored held-out, 5 seeds): **0.7829, gain
  +0.096** — vs the winner's in-sample +0.140. **~1/3 of the apparent gain is selection noise.
  Quote ~0.78, not 0.83.**
- union@6 vs retr_r@3 differ by **0.0003** — a coin flip at n=98. Don't agonise over the config.
- Averaged over k, **`retr` (0.771) ≈ `retr_r` (0.774) — equivalent.** (An earlier "retr_r is the
  better retriever" read was a single-cell artifact. Corrected.)
- **k matters more than the retriever, non-monotonically: k=3–5 is the sweet spot.** k=1 is too
  little evidence; k=8 *dilutes* it (retr_r@8 → 0.744) — the real passage gets buried.
- Mechanism is coherent: hallucination-class F1 **+0.20**, and the faithful-bias self-corrects
  (71% → ~52%, gold 52%) once the model can *see* the fact. **C1+retrieval (≈0.83 in-sample) lands
  at the grounded-band level (0.823)** — retrieval turns the weak band into a grounded-quality call.
- Best cell vs null: bootstrap 95% CI **[+0.025, +0.255]**, McNemar **p=0.050**. Real, but
  **n=98 is underpowered** — confirm before betting the submission on it.

---

## Kaggle inference budget — 5,000 rows in ≤9 h? **YES, ~7× margin**

Prompt lengths measured on the real `judge_input_test.json` (2,516 rows), Gemma tokenizer:

| config | mean prompt tok | p95 | est. 5,000 rows on 2×T4 | margin vs 9 h |
|---|---|---|---|---|
| null (closed-book) | 180 | 197 | ~0.6 h | — |
| **retr_r@3 (recommended)** | **482** | 642 | **1.1–1.3 h** | **~7×** |
| union@6 | 606 | 923 | 1.4–1.6 h | ~6× |
| retr@5 | 687 | 937 | 1.5–1.8 h | ~5× |

Output is only **~47 tokens/row** (median 40, p95 94), so decode is cheap; retrieval only adds
prefill. Estimates are anchored on MODELS.txt §4's own "5,000 rows in ~35 min" figure (Q4_K_M +
`llama-server -np 8 --cont-batching`) scaled by measured prompt tokens. **Even if that anchor is 5×
optimistic, retr_r@3 still fits (~6.5 h).** `union@6` is *cheaper* than `retr@5` because deduping
the two retrievers removes overlapping passages.

---

## HOW TO RUN INFERENCE ON KAGGLE GPU

> ⚠️ **Provenance:** the accuracy numbers above were measured on our own GPUs in **bf16 with HF
> transformers**. The recipe below is MODELS.txt §3/§4's llama.cpp pipeline (which the team reports
> works on Kaggle 2×T4 today) with only the prompt changed. **It has NOT been executed on Kaggle by
> us** — treat the first run as a smoke test, and re-validate accuracy at Q4 (see "Next", item 3).

### 0. Session setup
- Accelerator: **GPU T4 ×2**. Runtime limit 9 h (we need ~1.5 h).
- ⚠️ **Competition submissions usually run with INTERNET OFF.** Everything must be pre-uploaded as
  **Kaggle Datasets**:
  1. **the GGUF** — `mradermacher/TigerLLM-9B-it-GGUF` → `TigerLLM-9B-it.Q4_K_M.gguf`
     (i1/imatrix variant is a fine drop-in swap)
  2. **a CUDA-enabled llama.cpp** — prebuilt binaries or a `llama-cpp-python` wheel. Do NOT plan to
     `pip install` / compile at submission time with internet off.
  3. **phase-2 only:** the retrieval index + embedder (see §4 below)
- **No model conversion needed.** The winning method is the *base* model, so the stock GGUF is the
  artifact. (`lora_runs/tiger9b_c1_merged/` exists but is the **regressed** LoRA — do not ship it.)

### 1. Start llama-server
```bash
./llama-server \
  -m /kaggle/input/tigerllm-gguf/TigerLLM-9B-it.Q4_K_M.gguf \
  -ngl 99 \                 # all layers on GPU
  -sm layer \               # split across the 2x T4
  -np 8 \                   # 8 parallel slots  <-- the 4-6x throughput win (MODELS.txt §4)
  --cont-batching \
  -c 12288 \                # TOTAL context, SPLIT across slots -> 12288/8 = 1536 per slot
  -t 4 --host 127.0.0.1 --port 8080
```
**`-c` is the trap:** llama.cpp divides `-c` among `-np` slots. With retr_r@3 you need
≥ p95 prompt (642) + max_tokens (128) ≈ **770/slot**, so `-c 8192` (1024/slot) is the minimum and
`-c 12288` (1536/slot) is the safe choice. `union@6` (p95 923) needs `-c 12288`. If VRAM is tight,
add `--cache-type-k q8_0 --cache-type-v q8_0` before reducing `-np` — `-np` is where the speed is.

### 2. Build the prompt — must be BYTE-IDENTICAL to what we benchmarked
The 528-char instruction prefix is fixed. **Keep the `- CONTEXT [NULL]:` line even when you pass a
real context** — that is exactly what was measured, and the 0.78 depends on it. Do not "improve" it.

```python
PREFIX = (
"You are an expert fact-checker for Bengali (Bangla) QA. Given a QUESTION, optional CONTEXT, and a "
"RESPONSE, decide FAITHFUL or HALLUCINATED. Judge whether the content is supported/correct, NOT "
"whether it fully or precisely answers the question.\n"
"- CONTEXT [NULL]: judge from your knowledge; HALLUCINATED only on a CLEAR factual error. Accept "
"rounded/approximate/alternative/debatable values.\n"
"When genuinely uncertain, prefer FAITHFUL. Reason briefly. End with exactly one line: "
"'FINAL: 0' (hallucinated) or 'FINAL: 1' (faithful)."
)   # identical to lora_runs/eval_macro_f1.py:get_instruction_prefix()

def build_user_msg(ctx, q, r):
    return f"{PREFIX}\n\nCONTEXT: {ctx}\nQUESTION: {q}\nRESPONSE: {r}\n\nReason briefly, then give FINAL."

def ctx_from_row(row, field="retr_r", k=3, max_chars=600):
    ps = [p["passage"] for p in row[field][:k]]
    return "\n".join(f"[{j+1}] {p[:max_chars]}" for j, p in enumerate(ps))
```
Send via `/v1/chat/completions` so llama-server applies the GGUF's built-in Gemma-3 chat template
(`<start_of_turn>user … <end_of_turn>\n<start_of_turn>model\n`). Do not hand-roll the turn tags.

### 3. Drive it with 8 concurrent requests, parse, submit
```python
import json, re, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor

rows   = json.load(open("/kaggle/input/eval-inputs/judge_input_test.json"))
FINAL  = re.compile(r"FINAL:\s*([01])")
URL    = "http://127.0.0.1:8080/v1/chat/completions"

def judge(row):
    msg = build_user_msg(ctx_from_row(row, "retr_r", 3), row["prompt_bn"], row["response_bn"])
    r = requests.post(URL, json={"messages": [{"role": "user", "content": msg}],
                                 "temperature": 0, "max_tokens": 128}, timeout=600)
    txt = r.json()["choices"][0]["message"]["content"]
    m = FINAL.findall(txt)
    return int(m[-1]) if m else 1        # last verdict wins; default FAITHFUL when absent

with ThreadPoolExecutor(max_workers=8) as ex:   # match -np 8
    preds = list(ex.map(judge, rows))

pd.DataFrame({"id": [r["id"] for r in rows], "label": preds}).to_csv("submission.csv", index=False)
```
- **`temperature: 0`** (greedy) — everything above was measured greedy.
- **`max_tokens: 128`** — outputs are ~47 tok (p95 94); 128 is headroom without waste. Don't cut to
  32: short-output pressure is what broke the fine-tune.
- **Parse the LAST `FINAL: X`**, default to `1` when absent (the prompt says prefer FAITHFUL). Only
  ~0.3% of rows needed the fallback in our runs.
- Sanity check before submitting: **predicted-faithful rate should land ~50–60%.** If it comes back
  ~70%+, the context is not reaching the model — you are silently running closed-book.

### 4. Phase-2 only: LIVE retrieval (the critical-path task)
Phase-1's passages are precomputed in `judge_input_test.json`, so retrieval is **free**. Phase-2 has
zero paper samples, so you must retrieve in-notebook:
1. Embed the 414k corpus **offline**, ship the FAISS index + embedder as a Kaggle Dataset (the corpus
   is NOT in this bundle — get it from Ishraq).
2. In-notebook: embed the ~5k queries, FAISS top-k, feed into `ctx_from_row`. Query embedding + search
   is minutes; it fits the budget easily — but it must be **prepared in advance**.
3. Match the phase-1 recipe: **k=3–5**, `max_chars=600` per passage.

---

## What to do next (ranked)

1. **Ship the C1 voter WITH retrieval, k=3–5, config chosen a priori** (`retr_r@3` — tied-best
   accuracy at the lowest token cost). Do **not** tune the config on 98 rows.
2. **Confirm on `disagreement_dev.json`** (510 human-adjudicated rows). ⚠️ **NOT in this bundle** —
   ask Ishraq. Neither is the 414k corpus/retriever, so the other 69 closed-book labelled rows can't
   be retrieved for locally. At n=98 we have extracted about all the signal that exists;
   **more labelled rows are worth more than more tuning.**
3. **Re-validate at Q4_K_M.** Every number here is **bf16**. Q4 typically costs ~0.005–0.02 —
   probably harmless, but unmeasured. Re-run the 98-row paired test through llama.cpp.
4. **Build the phase-2 retrieval index** (§4 above). This is the critical path, not modelling.
5. **Only then consider SFT** — and distil rationales **grounded on retrieved passages** (rationale +
   `FINAL`), teaching *evidence-use*, not fact-memorisation. That targets the failure mode we
   measured. Plain decisive-target SFT is a proven loss.

## Traps

1. **`md-nishat-008/TigerLLM` is gated (401). `md-nishat-008/TigerLLM-9B-it` is not.** Use the second.
2. **It is Gemma-3, bf16, with a vision tower.** Freeze/drop the tower; deploy via **GGUF/llama.cpp,
   not vLLM** (MODELS.txt §2/§3).
3. **"9B" is a misnomer — it is Gemma-3-12B** (13.19B params incl. vision, ~23 GB bf16). It will NOT
   fit a 24 GB card for DDP training; we needed DeepSpeed ZeRO-3 to shard it.
4. **`-c` is split across `-np` slots** in llama-server — size it per-slot, not globally.
5. **Don't trust a single sweep cell at n=98.** Differences under ~0.05 are noise. Use selection-CV.

## Don't

- **Don't fine-tune on `finetune_data/` as-is.** Measured: −0.08 macro-F1 on C1.
- **Don't chase threshold calibration.** The logits are 100% saturated; there is no headroom.
- **Don't ship `lora_runs/tiger9b_c1_merged/`** — that is the regressed model. Ship the stock GGUF.
- Don't train on the test set. 134 colliding rows were stripped; keep it that way.
- Don't optimize for short outputs — that is precisely what broke the fine-tune.
- Don't trust a good synthetic-val number. Same generator that made the training set.

## Reference points (macro-F1)

| Reference point | macro-F1 |
|---|---|
| Tiger-9B base, standalone, full test | 0.801 |
| Tiger-9B base, **C1 band only** | **0.675** ← the number to beat |
| **Tiger-9B base + retrieval, C1 (ours, honest)** | **~0.78** ✅ |
| Tiger-9B + LoRA on `finetune_data`, C1 | 0.610 ❌ |
| Our best 4-way ensemble | 0.885 |
| Honest task ceiling (~20% ambiguous labels) | ~0.90–0.92 |

Tiger won't beat 0.885 alone — that isn't the job. The job is a stronger **C1 voter**, and retrieval
is how we get one.
