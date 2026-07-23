#!/usr/bin/env python
"""Measure real prompt/output token counts for each RAG config on the ACTUAL test file,
then do the Kaggle 9h budget arithmetic."""
import json, sys, statistics as st
sys.path.insert(0, "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs")
import eval_macro_f1 as E
from transformers import AutoTokenizer

P = "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST"
tok = AutoTokenizer.from_pretrained("md-nishat-008/TigerLLM-9B-it")
test = json.load(open(P + "/eval_inputs/judge_input_test.json"))
print(f"judge_input_test.json rows: {len(test)}")
prefix = E.get_instruction_prefix()
MAXCH = 600

def ctx_for(r, field, k):
    if field == "null": return "[NULL]"
    if field == "union":
        a = [p["passage"] for p in r["retr_r"][:(k+1)//2]]
        b = [p["passage"] for p in r["retr"][:k//2]]
        seen, ps = set(), []
        for p in a+b:
            if p not in seen: seen.add(p); ps.append(p)
        ps = ps[:k]
    else:
        ps = [p["passage"] for p in r[field][:k]]
    return "\n".join(f"[{j+1}] {p[:MAXCH]}" for j, p in enumerate(ps))

CFG = [("null",0), ("retr",3), ("retr_r",3), ("retr",5), ("union",6)]
rows = [r for r in test if r.get("retr") and r.get("retr_r")]
print(f"rows with retrieval: {len(rows)}\n")
stats = {}
for field, k in CFG:
    name = field if field == "null" else f"{field}@{k}"
    lens = []
    for r in rows:
        msg = [{"role":"user","content": E.build_user_msg(prefix, ctx_for(r, field, k),
                r.get("prompt_bn",""), r.get("response_bn",""))}]
        s = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        lens.append(len(tok(s, add_special_tokens=False)["input_ids"]))
    lens.sort()
    stats[name] = dict(mean=st.mean(lens), median=lens[len(lens)//2],
                       p95=lens[int(.95*len(lens))], mx=lens[-1])
    print(f"  {name:10s} prompt tokens: mean={st.mean(lens):7.1f}  median={lens[len(lens)//2]:5d}  "
          f"p95={lens[int(.95*len(lens))]:5d}  max={lens[-1]:5d}")

# output tokens (from the saved base generations, mean out was ~185 chars)
base = json.load(open(P + "/lora_runs/eval_results/base.json"))["predictions"]
olens = [len(tok(p["out"], add_special_tokens=False)["input_ids"]) for p in base]
olens.sort()
o_mean = st.mean(olens)
print(f"\n  output tokens (base, reasoning): mean={o_mean:.1f} median={olens[len(olens)//2]} "
      f"p95={olens[int(.95*len(olens))]}")

# ---- Budget arithmetic, calibrated to MODELS.txt sec4's own anchor:
# "5,000 rows in ~35 min" with FULL REASONING on closed-book prompts, Kaggle 2xT4,
# llama.cpp Q4_K_M, llama-server -np 8 --cont-batching.
N = 5000
ANCHOR_S = 35*60
null_p = stats["null"]["mean"]
print(f"\n=== Kaggle 2xT4 budget for {N} rows (9h = {9*3600}s) ===")
print(f"anchor (MODELS.txt sec4): {N} rows x (~{null_p:.0f} prompt + ~{o_mean:.0f} decode) tok = {ANCHOR_S}s\n")
# Solve prefill rate P and decode rate D consistent with the anchor, for a few decode-rate scenarios
for D in (250, 350, 450):
    dec_s = N*o_mean/D
    pre_s = ANCHOR_S - dec_s
    if pre_s <= 0:
        print(f"  [decode {D} tok/s] anchor implies negative prefill time -> scenario impossible"); continue
    Pr = N*null_p/pre_s
    print(f"  [decode {D} tok/s => implied prefill {Pr:.0f} tok/s]")
    for name in ("retr@3","retr_r@3","retr@5","union@6"):
        pt = stats[name]["mean"]
        t = N*pt/Pr + N*o_mean/D
        print(f"      {name:10s} prompt~{pt:6.0f} tok -> {t/3600:5.2f} h   "
              f"{'OK' if t<=9*3600 else 'OVER 9h'}  (x{ (9*3600)/t :.1f} margin)")
