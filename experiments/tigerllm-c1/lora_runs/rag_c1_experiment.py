#!/usr/bin/env python
"""Paired test: do retrieved passages fix the closed-book (C1) band?
Same 98 labelled closed-book rows, judged [NULL] (baseline) vs with top-k retrieved CONTEXT."""
import argparse, json, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
sys.path.insert(0, "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs")
import eval_macro_f1 as E

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="md-nishat-008/TigerLLM-9B-it")
ap.add_argument("--topk", type=int, default=3)
ap.add_argument("--field", default="retr", choices=["retr", "retr_r"])
ap.add_argument("--max-passage-chars", type=int, default=600)
ap.add_argument("--out", required=True)
args = ap.parse_args()

P = "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST"
samples = json.load(open(E.DATA))
test = json.load(open(P + "/eval_inputs/judge_input_test.json"))
norm = lambda s: " ".join(str(s).split())
tmap = {}
for r in test:
    tmap.setdefault(norm(r.get("prompt_bn", "")), r)

# closed-book labelled rows that have retrieval
rows = []
for i, s in enumerate(samples):
    if str(s.get("context", "")).strip() != "[NULL]":
        continue
    t = tmap.get(norm(s.get("prompt_bn")))
    if not t or not t.get(args.field):
        continue
    rows.append(dict(idx=i, label=s["label"], q=s["prompt_bn"], r=s["response_bn"],
                     passages=[p["passage"] for p in t[args.field][:args.topk]]))
print(f"closed-book rows with retrieval: {len(rows)}  (field={args.field}, topk={args.topk})")

prefix = E.get_instruction_prefix()
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForImageTextToText.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
model.eval()

prompts = []
for r in rows:
    ctx = "\n".join(f"[{j+1}] {p[:args.max_passage_chars]}" for j, p in enumerate(r["passages"]))
    msg = [{"role": "user", "content": E.build_user_msg(prefix, ctx, r["q"], r["r"])}]
    prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

preds, t0 = [], time.time()
BS = 8
for i in range(0, len(prompts), BS):
    enc = tok(prompts[i:i+BS], return_tensors="pt", padding=True, truncation=True,
              max_length=2048, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=256, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    for t in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
        preds.append(E.parse_verdict(t)[0])
    print(f"  {min(i+BS,len(prompts))}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)

y = [r["label"] for r in rows]
rag_m, rag_acc, rag_st = E.macro_f1(y, preds)

# paired baseline: same rows, [NULL] context, from the earlier base eval
base = {p["idx"]: p for p in json.load(open(P + "/lora_runs/eval_results/base.json"))["predictions"]}
bpred = [base[r["idx"]]["pred"] for r in rows]
b_m, b_acc, b_st = E.macro_f1(y, bpred)

print(f"\n===== PAIRED C1 TEST on {len(rows)} closed-book labelled rows =====")
print(f"  BASELINE (context=[NULL]):   macro-F1={b_m:.4f}  acc={b_acc:.4f}  "
      f"F1(faithful)={b_st[1]['f1']:.3f} F1(halluc)={b_st[0]['f1']:.3f}  pred1={sum(bpred)}/{len(bpred)}")
print(f"  RAG (top-{args.topk} {args.field}):        macro-F1={rag_m:.4f}  acc={rag_acc:.4f}  "
      f"F1(faithful)={rag_st[1]['f1']:.3f} F1(halluc)={rag_st[0]['f1']:.3f}  pred1={sum(preds)}/{len(preds)}")
print(f"  DELTA: {rag_m-b_m:+.4f} macro-F1   (gold faithful={sum(y)}/{len(y)})")
flips_gain = sum(1 for a, b, g in zip(bpred, preds, y) if a != g and b == g)
flips_loss = sum(1 for a, b, g in zip(bpred, preds, y) if a == g and b != g)
print(f"  fixed={flips_gain}  broke={flips_loss}")
json.dump(dict(n=len(rows), field=args.field, topk=args.topk,
               baseline=dict(macro_f1=b_m, acc=b_acc), rag=dict(macro_f1=rag_m, acc=rag_acc),
               delta=rag_m-b_m, fixed=flips_gain, broke=flips_loss,
               rows=[dict(idx=r["idx"], gold=r["label"], base=bp, rag=pp)
                     for r, bp, pp in zip(rows, bpred, preds)]),
          open(args.out, "w"), ensure_ascii=False, indent=2)
print(f"wrote {args.out}")
