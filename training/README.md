# Training — a negative result

**Nothing in this directory ships.** The submitted judge is the stock, public `Qwen/Qwen3-32B-AWQ` with
**zero fine-tuning** and no trained parameters of ours. There is no model checkpoint to attach, because
we do not use one.

This directory is here because the fine-tuning experiment is a *result*, and "we chose not to fine-tune"
is a far weaker claim than "we fine-tuned, measured it, and it lost."

## What happened

| Fine-tune | Rows | Base (dev macro-F1) | Tuned | Δ |
|---|---:|---:|---:|---:|
| Qwen3-32B, QLoRA r=16, 1 epoch, ~24 h on RTX 3090 | 60,026 | 0.832 | **0.708** | **−0.124** |
| TigerLLM-9B, QLoRA | 20,000 | 0.748 | **0.646** | −0.102 |

The regression concentrated **in the band the training data was built to fix** — closed-book cultural
knowledge fell **0.809 → 0.618 (−0.191)** — and every domain with a dedicated slice got worse (idiom
error 20% → 50%, math error 0% → 44%).

Three causes, diagnosed after the fact:

1. **Sequence packing without response masking** — the loss covered whole 2048-token blocks, so ~99.5% of
   the gradient budget went to reproducing Bengali text rather than to the ~10-token verdict.
2. **One full epoch with no intermediate checkpoints** — nothing earlier to fall back to.
3. **LR 1e-4 for r=16** — aggressive, and it de-calibrated a judge whose "prefer faithful when unsure"
   prior was load-bearing.

A **pre-registered held-out gate** — measure zero-shot on the eval sets *before* training, never ship a
tuned model that does not beat it — caught this before a leaderboard submission was spent on it. We
dropped the track and put the remaining time into corpus curation, which then delivered 0.894 → **0.913**.

For scale: the shipped retrieval + routing system beats this fine-tune by **+0.205 macro-F1** on the same
budget.

## Contents

- **[`CUTIEPOOKIEURZA_training_notebook.ipynb`](CUTIEPOOKIEURZA_training_notebook.ipynb)** — the run, annotated: the recipe, each flaw marked at
  the line that causes it, the results, and what we would change.

This is a **lab-machine** notebook, not a Kaggle one. The rules make the training notebook optional and do
not require it to be Kaggle-runnable. It needs a single **24 GB+ GPU** (3090/4090/A5000/L4) and the
`FineTuning/` bundle for its data and render module.

## The second fine-tune

A separate workstream fine-tuned **TigerLLM-9B** (really Gemma-3-12B) as a C1 specialist, on different
hardware with a different framework. It regressed too — ALL 0.748 → 0.646, closed-book 0.691 → 0.610 —
by a *different* mechanism: decisive-only SFT targets collapsed the model's mean output from 185
characters to 8, training away the step-by-step reasoning. Different cause, same casualty: **the ability
to reason before judging.**

That track also ran the control we did not: on the same model and the same rows, changing *only* the
injected context, retrieval took C1 from 0.687 to **~0.78 honest**. Full detail, including the
selection-CV correction and the calibration dead end, in
[`../experiments/tigerllm-c1/`](../experiments/tigerllm-c1/).

Two model families, two frameworks, two evaluation surfaces — fine-tuning lost both times, retrieval won.

## Scope of the claim

This refutes **our recipes**, not fine-tuning as an approach. With response masking, rationale-bearing
targets, earlier stopping and a lower learning rate, a fine-tuned Bengali hallucination judge remains
plausible — we say so in the paper. What the experiments establish is that under a fixed GPU budget,
curating retrievable knowledge returned more than updating weights.

See [`../MODELS.md`](../MODELS.md) §7 for how this fits the wider model journey.
