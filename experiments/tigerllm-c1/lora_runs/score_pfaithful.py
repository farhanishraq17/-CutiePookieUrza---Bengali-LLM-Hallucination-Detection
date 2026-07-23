#!/usr/bin/env python
"""Extract P(faithful) at the FINAL: verdict position (model still reasons first).
Single greedy pass with output_scores; renormalise over the {0,1} digit tokens."""
import argparse, json, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
sys.path.insert(0, "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs")
import eval_macro_f1 as E

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-new-tokens", type=int, default=128)
ap.add_argument("--batch-size", type=int, default=8)
args = ap.parse_args()

data = json.load(open(E.DATA))
prefix = E.get_instruction_prefix()
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token

def ids_for(strs):
    out = []
    for s in strs:
        i = tok.convert_tokens_to_ids(s)
        if i is not None and i != tok.unk_token_id and i >= 0: out.append(i)
    return sorted(set(out))
ID1 = ids_for(["1", "▁1"]); ID0 = ids_for(["0", "▁0"])
print("digit token ids -> 1:", ID1, " 0:", ID0)
assert ID1 and ID0, "could not resolve digit token ids"

model = AutoModelForImageTextToText.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
model.eval()

prompts = []
for r in data:
    msg = [{"role": "user", "content": E.build_user_msg(prefix, r.get("context", "[NULL]"),
            r.get("prompt_bn", ""), r.get("response_bn", ""))}]
    prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

recs, t0 = [], time.time()
for i in range(0, len(prompts), args.batch_size):
    batch = prompts[i:i + args.batch_size]
    enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024,
              add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id,
                             return_dict_in_generate=True, output_scores=True)
    gen = out.sequences[:, enc["input_ids"].shape[1]:]
    for b in range(len(batch)):
        idx = i + b
        toks = gen[b].tolist()
        running, found, p1n = "", None, None
        for t, tid in enumerate(toks):
            piece = tok.decode([tid])
            if piece.strip() in ("0", "1") and running.rstrip().endswith("FINAL:"):
                found = t; break
            running += piece
        text = tok.decode(toks, skip_special_tokens=True).strip()
        if found is not None:
            probs = torch.softmax(out.scores[found][b].float(), dim=-1)
            p1 = probs[ID1].sum().item(); p0 = probs[ID0].sum().item()
            p1n = p1 / (p1 + p0) if (p1 + p0) > 0 else None
        gp, _ok = E.parse_verdict(text)
        recs.append(dict(idx=idx, label=data[idx]["label"],
                         closed_book=str(data[idx].get("context", "")).strip() == "[NULL]",
                         p_faithful=p1n, greedy_pred=gp, found_step=found, out=text[:300]))
    print(f"[{args.tag}] {min(i+args.batch_size,len(prompts))}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)

nmiss = sum(1 for r in recs if r["p_faithful"] is None)
print(f"[{args.tag}] rows without a locatable FINAL digit: {nmiss}/{len(recs)}")
json.dump(dict(tag=args.tag, model=args.model, records=recs), open(args.out, "w"),
          ensure_ascii=False, indent=2)
print(f"[{args.tag}] wrote {args.out}")
