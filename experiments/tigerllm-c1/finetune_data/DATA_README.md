# Bengali Hallucination — C1 Judge SFT dataset (Stage-1, handoff)

Synthetic supervised-fine-tuning set for a **Bengali hallucination JUDGE** (input = QUESTION + RESPONSE,
output = FAITHFUL/HALLUCINATED). Built by perturbation from a 414k-passage Bengali knowledge corpus.
**Task = train a judge, NOT a generator.**

## Files
| File | Rows | Format |
|---|---|---|
| `sft_c1_ready.train.jsonl` | 17,998 | **ready to train** — `{"messages":[{user},{assistant}]}` (TRL/SFTTrainer conversational) |
| `sft_c1_ready.val.jsonl` | 1,998 | same, held-out |
| `sft_c1_raw.train.jsonl` | 17,998 | raw tuples `{context, prompt_bn, response_bn, label, _sid, _type}` (reformat as you like) |
| `sft_c1_raw.val.jsonl` | 1,998 | same |

- **label:** `1` = faithful, `0` = hallucinated. Balanced (~50/50).
- Assistant target in the ready files is a **decisive verdict** (`FINAL: 1` / `FINAL: 0`). If you want a
  chain-of-thought judge, generate brief rationales (a strong teacher model) and prepend them before `FINAL:`.
- All rows are **closed-book C1** (`context=[NULL]`, Bangladeshi cultural/GK/lexical facts) — the band where the
  judge is weakest (over-strictness). Split is **by source id**, so train/val don't share a source fact.

## How the negatives were made (perturbation, no LLM)
- `faithful` (label 1): real question + correct short answer.
- `neg_numeric` (label 0): the salient number/date shifted to a nearby wrong value.
- `neg_distractor` (label 0): answer swapped for another same-category answer.
- `lenient_pos_REVIEW` (label 1): "প্রায় X" approximate-but-still-correct (teaches leniency).

## ⚠️ Caveats — READ BEFORE TRAINING
1. **Not native-verified yet.** This is a first-draft auto-generated set. A native Bengali speaker (Tamim)
   should spot-check a sample; expect some label noise.
2. **`neg_numeric` can occasionally be still-true** (a perturbation that lands near the real value). Consider a
   distance-guard or drop borderline numeric negatives.
3. **`lenient_pos_REVIEW` template is naive** ("প্রায়" only reads right for magnitudes, not counts) — filter or
   regenerate these.
4. **Closed-book C1 only (Stage-1).** No grounded/retrieval/math examples yet. Don't expect it to fix those bands.
5. **Leak-safe:** questions colliding with the competition test set were removed — keep it that way; don't add
   test rows.

## Suggested SFT
- QLoRA (r=16–32) on a **Llama-family** Bengali base (vLLM-servable → mergeable → AWQ). Gemma-3 bases hit a
  T4 dtype wall — avoid for deployment.
- Validate on the held-out `val` split **and** a real labeled dev set (the 299 / disagreement rows), not just this.
