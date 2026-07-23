# =====================================================================================
#  STAGE-1 SFT DATA GENERATOR (NO LLM) — perturbation labels from the QA-shaped corpus rows.
#  Turns the ~10.4k "প্রশ্ন: … উত্তর: …" rows of bh-corpus-v6/c1_corpus.jsonl into balanced
#  labeled judge examples {context, prompt_bn, response_bn, label} matching the 299/test schema.
#  label 1 = faithful, 0 = hallucinated. Closed-book C1 (context = "[NULL]") — exactly the band
#  where Gemma's error is over-strictness. LLM-free; run locally in seconds.
#
#  Two negative operators (plausible-but-wrong, not obviously-wrong):
#    - numeric-perturb : shift the salient number/date/year to a nearby wrong value (same digit script)
#    - distractor-swap : replace the answer with another SAME-(band,category) answer of similar length
#  Plus a small, FLAGGED leniency-positive set (approx-qualified numeric) to teach "imprecise=OK".
#
#  Leakage-safe: skips any QA whose question collides (normalized) with test/299 prompts.
#  Split: by source-id so faithful+negative twins never straddle train/val.
# =====================================================================================
import json, io, re, random, os
from collections import Counter, defaultdict

random.seed(1729)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORPUS = os.path.join(ROOT, "_kaggle_upload", "bh-corpus-v6", "c1_corpus.jsonl")
TEST   = os.path.join(ROOT, "_kaggle_upload", "bh-corpus-v6", "judge_input_test.json")
S299   = os.path.join(ROOT, "data", "dataset samples.json")
OUT    = os.path.join(HERE, "sft_c1_qa.jsonl")
OUT_TR = os.path.join(HERE, "sft_c1_qa.train.jsonl")
OUT_VA = os.path.join(HERE, "sft_c1_qa.val.jsonl")
OUT_VE = os.path.join(HERE, "verify_sample.jsonl")
LENIENT_FRAC = 0.15          # share of numeric faithfuls that also get an "approx" lenient twin
VAL_FRAC = 0.10

QA = re.compile(r"প্রশ্ন[:：]\s*(.+?)\s*উত্তর[:：]\s*(.+)", re.S)
BN = "০১২৩৪৫৬৭৮৯"; B2A = {c: str(i) for i, c in enumerate(BN)}; A2B = {str(i): c for i, c in enumerate(BN)}
DIGIT_RUN = re.compile(r"[0-9০-৯]+")

def norm(s):
    s = re.sub(r"\s+", "", str(s)); return re.sub(r"[?？।.,:：'\"()]", "", s)
def to_int(run):   return int("".join(B2A.get(c, c) for c in run))
def to_script(n, bengali):
    s = str(n); return "".join(A2B[c] for c in s) if bengali else s

def perturb_numeric(ans):
    """Shift the longest digit-run to a nearby plausible-but-wrong value; keep digit script."""
    runs = list(DIGIT_RUN.finditer(ans))
    if not runs: return None
    m = max(runs, key=lambda r: len(r.group()))
    run = m.group(); bengali = run[0] in BN; val = to_int(run)
    if 1000 <= val <= 2100:          delta = random.choice([-3, -2, -1, 1, 2, 3])          # year
    elif val <= 12:                  delta = random.choice([-3, -2, -1, 1, 2, 3])          # day/month
    else:                            delta = random.choice([-9, -5, -3, -2, 2, 3, 5, 9])   # generic
    new = val + delta
    if new < 0 or new == val: new = val + 1
    rep = to_script(new, bengali)
    return ans[:m.start()] + rep + ans[m.end():]

def main():
    # ---- leakage ban-set: normalized prompts from test + 299 ----
    ban = set()
    for r in json.load(io.open(TEST, encoding="utf-8")): ban.add(norm(r.get("prompt_bn", "")))
    for r in json.load(io.open(S299, encoding="utf-8")): ban.add(norm(r.get("prompt_bn", "")))

    # ---- pass 1: collect clean QA rows + answer pools by (band, category) ----
    rows = []; pools = defaultdict(list)
    stats = Counter()
    for line in io.open(CORPUS, encoding="utf-8"):
        if not line.strip(): continue
        o = json.loads(line); m = QA.search(o.get("passage", ""))
        if not m: continue
        q, a = m.group(1).strip(), m.group(2).strip()
        stats["qa_total"] += 1
        if not q or not a or len(a) > 40: stats["skip_badlen"] += 1; continue
        if norm(q) in ban: stats["skip_leak"] += 1; continue
        key = (o.get("band"), o.get("category"))
        rows.append({"sid": o["id"], "band": o.get("band"), "cat": o.get("category"), "q": q, "a": a, "key": key})
        pools[key].append(a)

    # ---- pass 2: emit faithful + one hard negative per row (+ optional lenient twin) ----
    ex = []
    def add(sid, q, resp, label, typ):
        ex.append({"context": "[NULL]", "prompt_bn": q, "response_bn": resp, "label": label,
                   "_sid": sid, "_type": typ})
    for r in rows:
        add(r["sid"], r["q"], r["a"], 1, "faithful")                      # positive
        numeric = bool(DIGIT_RUN.search(r["a"]))
        neg = perturb_numeric(r["a"]) if numeric else None
        if neg and neg != r["a"]:
            add(r["sid"], r["q"], neg, 0, "neg_numeric")
        else:                                                            # distractor swap
            pool = [x for x in pools[r["key"]] if x != r["a"] and 0.5 <= len(x)/max(len(r["a"]),1) <= 2.0]
            if pool:
                add(r["sid"], r["q"], random.choice(pool), 0, "neg_distractor")
            else:
                stats["no_negative"] += 1
        if numeric and random.random() < LENIENT_FRAC:                   # FLAGGED lenient positive
            add(r["sid"], r["q"], "প্রায় " + r["a"], 1, "lenient_pos_REVIEW")

    random.shuffle(ex)
    # ---- split by source id (twins stay together) ----
    sids = sorted({e["_sid"] for e in ex}); random.shuffle(sids)
    val_sids = set(sids[: int(len(sids) * VAL_FRAC)])
    tr = [e for e in ex if e["_sid"] not in val_sids]
    va = [e for e in ex if e["_sid"] in val_sids]

    def dump(path, data):
        with io.open(path, "w", encoding="utf-8") as f:
            for e in data: f.write(json.dumps(e, ensure_ascii=False) + "\n")
    dump(OUT, ex); dump(OUT_TR, tr); dump(OUT_VA, va)
    dump(OUT_VE, [e for e in ex if e["_type"] == "lenient_pos_REVIEW"][:80] + random.sample(ex, 120))

    print("=== corpus parse ===", dict(stats))
    print(f"clean QA rows used: {len(rows)}")
    print(f"examples: total={len(ex)}  train={len(tr)}  val={len(va)}")
    print("label dist:", dict(Counter(e["label"] for e in ex)))
    print("type dist :", dict(Counter(e["_type"] for e in ex)))
    print("band dist :", dict(Counter(r["band"] for r in rows)))
    print(f"written -> {OUT}\n           {OUT_TR}\n           {OUT_VA}\n           {OUT_VE}")

if __name__ == "__main__":
    main()
