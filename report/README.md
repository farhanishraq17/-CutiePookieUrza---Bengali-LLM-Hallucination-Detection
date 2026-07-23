# Technical report

**[`CutiePookieUrza_Technical_Report.pdf`](CutiePookieUrza_Technical_Report.pdf)** — 4 pages excluding
references, IEEE conference format.

> *Culture over Capacity: A Retrieval-Augmented, Fine-Tuning-Free Judge for Trustworthy and Culturally
> Grounded Bengali Hallucination Detection*
>
> Md. Farhan Ishraq, Farhan Tahsin Khan (Islamic University of Technology) ·
> Tamim Muhammad Rayeed (University of Dhaka)

## Abstract

The rapid progress of large language models on standard hallucination benchmarks raises a key question:
can model alignment and fine-tuning reliably catch hallucinations in short-answer, low-resource and
culturally-situated contexts? We show that fine-tuning fails here, and instead present a
retrieval-augmented LLM-as-judge system for detecting hallucinations in Bengali question–answer pairs.
Rather than updating weights, we pair an open-weight reasoning model (Qwen3-32B-AWQ) with a purpose-built
**432,142-passage Bengali knowledge corpus** and a **category-aware router** that dispatches each input
to one of five verification paths: grounded claim extraction, response-aware dense retrieval, an
authoritative idiom dictionary, strict self-solved math checking, or calibrated closed-book judgment. The
system reaches **macro-F1 0.913** on the public leaderboard, matching a frontier proprietary model's
0.912 on our dev set, with every gain coming from *data curation and inference-time routing* and none
from weight updates. We support this design with extensive negative results: a completed 60k-example
QLoRA fine-tune *regressed* 0.832→0.708; self-consistency, few-shot prompting, weaker-model cascades and
white-box internal-state probing all fail on this task. Finally, we show ~38% of the public test overlaps
a public source dataset, explaining >0.95 leaderboard scores as source lookup that cannot survive a
held-out fold.

## Figures

| | |
|---|---|
| ![architecture](../figures/fig1_architecture.png) | **Fig. 1** — system architecture |
| ![router](../figures/fig2_router.png) | **Fig. 2** — the five-path category router |

Figures 3–6 (score progression, per-band comparison, corpus-vs-score, efficiency) appear in
[`../docs/RESULTS.md`](../docs/RESULTS.md) and [`../MODELS.md`](../MODELS.md) with their underlying data.

## Building the PDF

Source is in [`latex/`](latex/). It is **LuaLaTeX/XeLaTeX only** — it uses `fontspec` and requires the
**Noto Serif Bengali** font for the Bengali title term (ships with TeX Live and Overleaf).

```bash
cd latex
lualatex paper && bibtex paper && lualatex paper && lualatex paper
```

`acl.sty` and the ACL template files are **not** included: the paper is IEEEtran, and those were unused
leftovers from the original template download.

Every work cited in `latex/references.bib` is collected as a PDF in
[`../Research Papers/`](../Research%20Papers/), with filenames matching the BibTeX keys.

> **The PDF is authoritative.** It was compiled from the Overleaf project, which is canonical for the
> source. The committed `latex/paper.tex` is a local copy and may lag the PDF by minor edits — the title
> in particular differs from an earlier working version.
