#!/usr/bin/env python
"""Sweep retrieval configs for the C1 band on the 98 labelled closed-book rows.
Loads the model ONCE; saves per-row preds per config for honest selection analysis."""
import json, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
sys.path.insert(0, "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs")
import eval_macro_f1 as E

P = "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST"
MODEL = "md-nishat-008/TigerLLM-9B-it"
OUT = P + "/lora_runs/eval_results/sweep_rag.json"
MAXCH = 600

samples = json.load(open(E.DATA))
test = json.load(open(P + "/eval_inputs/judge_input_test.json"))
norm = lambda s: " ".join(str(s).split())
tmap = {}
for r in test:
    tmap.setdefault(norm(r.get("prompt_bn", "")), r)

rows = []
for i, s in enumerate(samples):
    if str(s.get("context", "")).strip() != "[NULL]":
        continue
    t = tmap.get(norm(s.get("prompt_bn")))
    if not t or not t.get("retr") or not t.get("retr_r"):
        continue
    rows.append(dict(idx=i, label=s["label"], q=s["prompt_bn"], r=s["response_bn"],
                     retr=[p["passage"] for p in t["retr"]],
                     retr_r=[p["passage"] for p in t["retr_r"]]))
print(f"rows: {len(rows)}  gold_faithful={sum(r['label'] for r in rows)}", flush=True)

def ctx_for(row, field, k):
    if field == "null":
        return "[NULL]"
    if field == "union":
        a = row["retr_r"][:(k + 1) // 2]; b = row["retr"][:k // 2]
        seen, ps = set(), []
        for p in a + b:
            if p not in seen:
                seen.add(p); ps.append(p)
        ps = ps[:k]
    else:
        ps = row[field][:k]
    return "\n".join(f"[{j+1}] {p[:MAXCH]}" for j, p in enumerate(ps))

CONFIGS = [("null", 0)] + [(f, k) for f in ("retr", "retr_r") for k in (1, 3, 5, 8)] \
          + [("union", 3), ("union", 6)]

prefix = E.get_instruction_prefix()
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
model.eval()
print("model loaded", flush=True)

y = [r["label"] for r in rows]
results = {}
for field, k in CONFIGS:
    name = f"{field}" if field == "null" else f"{field}@{k}"
    prompts = []
    for r in rows:
        msg = [{"role": "user", "content": E.build_user_msg(prefix, ctx_for(r, field, k), r["q"], r["r"])}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    preds, t0, BS = [], time.time(), 8
    for i in range(0, len(prompts), BS):
        enc = tok(prompts[i:i+BS], return_tensors="pt", padding=True, truncation=True,
                  max_length=3072, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=256, do_sample=False, temperature=None,
                               top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        for t in tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
            preds.append(E.parse_verdict(t)[0])
    m, acc, st = E.macro_f1(y, preds)
    results[name] = dict(field=field, k=k, macro_f1=m, acc=acc,
                         f1_faithful=st[1]["f1"], f1_halluc=st[0]["f1"],
                         pred1=sum(preds), preds=preds)
    print(f"  {name:12s} macro-F1={m:.4f} acc={acc:.4f} F1h={st[0]['f1']:.3f} "
          f"pred1={sum(preds)}/{len(preds)}  ({time.time()-t0:.0f}s)", flush=True)

json.dump(dict(n=len(rows), gold=y, idx=[r["idx"] for r in rows], results=results),
          open(OUT, "w"), ensure_ascii=False, indent=2)
print("\n===== SWEEP (sorted) =====")
for name, d in sorted(results.items(), key=lambda x: -x[1]["macro_f1"]):
    print(f"  {name:12s} macro-F1={d['macro_f1']:.4f}  (delta vs null "
          f"{d['macro_f1']-results['null']['macro_f1']:+.4f})")
print("wrote", OUT)
