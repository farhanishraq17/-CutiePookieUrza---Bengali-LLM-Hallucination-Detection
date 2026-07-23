#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble round-2 corpus ADDITIONS from all collected bands, matching the
existing v3 schema {id, band, source, passage}. Dedups within-additions and
against the existing v3 corpus. Emits c1_corpus_round2_additions.jsonl + report.

PROVENANCE SCRIPT — documents how assets/c1_corpus_round2.jsonl was built; it is NOT part of the
inference kernel and is not run on Kaggle. It ran locally against a scraped source tree, so the
ROOT/ROOT1/V3 paths below are hardcoded to that machine — edit them before running. The finished
corpus (432,142 passages) is committed at assets/c1_corpus_round2.jsonl, so you do not need to
re-run this to reproduce the result. See docs/ASSETS.md.
"""
import os, re, json, csv, glob, sys
csv.field_size_limit(10**7)

ROOT = r"D:\VSCODE\ICT FEST Datathon\Post FineTuning\datasets\Random Dataset Collection\Exam Questions & Answers 2"
ROOT1 = r"D:\VSCODE\ICT FEST Datathon\Post FineTuning\datasets\Random Dataset Collection\Exam Questions & Answers"
V3 = r"D:\VSCODE\ICT FEST Datathon\Post FineTuning\kernels\corpus_v3\c1_corpus_v3.jsonl"
HERE = os.path.dirname(__file__)

def norm(s):  # for dedup keys
    return re.sub(r'\s+', ' ', (s or '')).strip().lower()

rows = []          # (band, source, passage)
def add(band, source, passage):
    passage = re.sub(r'\s+', ' ', passage).strip()
    if len(passage) >= 8:
        rows.append((band, source, passage))

# ---------- 1) BCS bank (from extract_bcs.py output) ----------
def strip_opt(ans):
    return re.sub(r'^[কখগঘ]\)\s*', '', ans).strip()
bcs = [json.loads(l) for l in open(os.path.join(HERE, "bcs_parsed.jsonl"), encoding="utf-8")]
for r in bcs:
    q, a = r["question"].strip(), strip_opt(r["answer"])
    if not a or 'livemcq' in (q+a).lower() or 'যোগাযোগ' in q+a:
        continue
    add("bcs", "livemcq_bcs_10_49", f"প্রশ্ন: {q} উত্তর: {a}")

# ---------- 2) Bagdhara idioms (10k) ----------
n=0
for fp in glob.glob(os.path.join(ROOT, "Bangla Idioms Dataset", "*.json")):
    try:
        d = json.load(open(fp, encoding="utf-8"))
    except Exception:
        continue
    idiom = (d.get("idiom") or "").strip()
    mean = (d.get("figurative_meaning_bn") or "").strip()
    if not idiom or not mean:
        continue
    ex = (d.get("example_sentences_in_bangla") or [""])[0].strip()
    p = f"বাগধারা: {idiom} — অর্থ: {mean}।"
    if ex: p += f" উদাহরণ: {ex}"
    add("idiom", "bagdhara10k", p); n+=1

# ---------- 3) Proverbs (LLMProverbMT bn_en) ----------
pf = os.path.join(ROOT, "LLMProverbMT", "curated_data", "proverb_translation", "bn_en.csv")
if os.path.exists(pf):
    for row in csv.DictReader(open(pf, encoding="utf-8")):
        prov = (row.get("proverb") or row.get("source") or "").strip()
        tr = (row.get("translation") or row.get("target") or "").strip()
        if prov and tr:
            add("proverb", "llmproverbmt", f"প্রবাদ: {prov} — অর্থ (ইংরেজি): {tr}")

# ---------- 4) Bengali poem attribution + line passages ----------
DS = os.path.join(ROOT, "Bengali-Poem-Dataset", "dataset")
for poet in os.listdir(DS):
    pdir = os.path.join(DS, poet)
    if not os.path.isdir(pdir): continue
    for title in os.listdir(pdir):
        tdir = os.path.join(pdir, title)
        poem = os.path.join(tdir, f"{title}.txt")
        if not os.path.isfile(poem): continue
        add("literature", "bangla-kobita", f"রচনা: {title} — কবি/লেখক: {poet}")
        try:
            lines = [l.strip() for l in open(poem, encoding="utf-8") if l.strip()][:6]
        except Exception:
            lines = []
        if lines:
            add("literature", "bangla-kobita",
                f"{' '.join(lines)} — রচনা: {title}, কবি: {poet}")

# ---------- 5) englit: classics.csv work->author ----------
cf = os.path.join(ROOT1, "classics.csv")
lit_authors = set()  # surnames for quotes filter
if os.path.exists(cf):
    for row in csv.DictReader(open(cf, encoding="utf-8")):
        title = (row.get("bibliography.title") or "").strip()
        au = (row.get("bibliography.author.name") or "").strip()  # "Austen, Jane"
        if not title or not au: continue
        full = " ".join(reversed([x.strip() for x in au.split(",")])) if "," in au else au
        add("englit", "gutenberg_classics", f"প্রশ্ন: '{title}' গ্রন্থের রচয়িতা কে? উত্তর: {full}")
        add("englit", "gutenberg_classics", f"Q: Who is the author of '{title}'? A: {full}")
        surname = au.split(",")[0].strip()            # "Austen, Jane" -> "Austen"
        if len(surname) >= 4:
            lit_authors.add(surname.lower())

# ---------- 6) englit line->author from quotes-500k (literary-filtered) ----------
qf = os.path.join(ROOT, "quotes-500k", "quotes.csv")
PER_AUTHOR_CAP = 5
kept=0
if os.path.exists(qf):
    by_author = {}                                     # surname -> list[(len, quote, author)]
    for row in csv.DictReader(open(qf, encoding="utf-8")):
        quote = (row.get("quote") or "").strip().strip('“”"')
        author = (row.get("author") or "").strip()
        if not quote or not author or len(quote) < 12 or len(quote) > 200:
            continue
        head = author.split(",")[0].strip()          # "Percy Bysshe Shelley"
        if "," not in author:                          # require cited work
            continue
        stoks = re.findall(r"[A-Za-z]{4,}", head)
        surname = stoks[-1].lower() if stoks else ""   # match on SURNAME only
        if surname in lit_authors:                     # canonical literary author
            by_author.setdefault(surname, []).append((len(quote), quote, author))
    for surname, lst in by_author.items():
        lst.sort()                                     # shortest (pithiest) first
        for _, quote, author in lst[:PER_AUTHOR_CAP]:
            add("englit", "quotes500k", f"উক্তি: \"{quote}\" — লেখক/কবি: {author}")
            kept+=1

# ---------- 7) intl_gk seed ----------
igf = os.path.join(ROOT1, "intl_gk_seed_corpus.csv")
if os.path.exists(igf):
    for row in csv.DictReader(open(igf, encoding="utf-8")):
        q=(row.get("question") or "").strip(); at=(row.get("attribute") or "").strip()
        a=(row.get("answer") or "").strip()
        if q and a:
            add("intl_gk", "seed", f"প্রশ্ন: {q} — {at}? উত্তর: {a}")

# ---------- dedup (within + against existing v3) ----------
existing = set()
if os.path.exists(V3):
    for l in open(V3, encoding="utf-8"):
        try: existing.add(norm(json.loads(l)["passage"]))
        except Exception: pass

seen=set(); out=[]; startid=600000
from collections import Counter
bandc=Counter(); dropc=0
for band, source, passage in rows:
    k = norm(passage)
    if k in seen or k in existing:
        dropc+=1; continue
    seen.add(k)
    out.append({"id": startid+len(out), "band": band, "source": source, "passage": passage})
    bandc[band]+=1

outp = os.path.join(HERE, "c1_corpus_round2_additions.jsonl")
with open(outp, "w", encoding="utf-8") as f:
    for d in out:
        f.write(json.dumps(d, ensure_ascii=False)+"\n")

print("=== round-2 corpus additions ===")
for b,c in bandc.most_common():
    print(f"  {b:12s} {c}")
print(f"  quotes500k kept (pre-dedup): {kept}")
print(f"TOTAL additions: {len(out)}  (deduped out: {dropc})")
print("->", outp)
