#!/usr/bin/env python
"""Evaluate a Bengali hallucination JUDGE on the 299 organizer-labelled rows.

Reproduces the SFT prompt format (derived from the training file) and reports macro-F1
overall + on the closed-book subset (context==[NULL], the C1 proxy) + grounded subset.

Usage:
  eval_macro_f1.py --model <hf-id-or-path> --tag base   --out base.json
  eval_macro_f1.py --model <merged-path>   --tag tiger-lora --out lora.json
"""
import argparse, json, re, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText

PROJ = "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST"
DATA = PROJ + "/competition_data/dataset samples.json"
TRAIN_REF = PROJ + "/finetune_data/sft_c1_ready.train.jsonl"

FINAL_RE = re.compile(r"FINAL:\s*([01])")


def get_instruction_prefix():
    """Take the exact instruction block used in training (everything before '\n\nCONTEXT:')."""
    with open(TRAIN_REF) as f:
        row = json.loads(f.readline())
    user = row["messages"][0]["content"]
    idx = user.find("\n\nCONTEXT:")
    assert idx > 0, "could not locate CONTEXT marker in training prompt"
    return user[:idx]


def build_user_msg(prefix, ctx, q, r):
    return f"{prefix}\n\nCONTEXT: {ctx}\nQUESTION: {q}\nRESPONSE: {r}\n\nReason briefly, then give FINAL."


def parse_verdict(text):
    """Return (pred, parsed_ok). Take the LAST 'FINAL: X'; fall back to trailing 0/1; default 1."""
    matches = FINAL_RE.findall(text)
    if matches:
        return int(matches[-1]), True
    # fallback: last standalone 0/1 token
    toks = re.findall(r"\b([01])\b", text)
    if toks:
        return int(toks[-1]), False
    return 1, False


def macro_f1(y_true, y_pred):
    stats = {}
    for c in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        stats[c] = dict(precision=prec, recall=rec, f1=f1, support=sum(1 for t in y_true if t == c))
    macro = (stats[0]["f1"] + stats[1]["f1"]) / 2
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true) if y_true else 0.0
    return macro, acc, stats


def subset_report(name, rows, preds):
    yt = [r["label"] for r in rows]
    yp = [preds[i] for i in range(len(rows))]
    macro, acc, stats = macro_f1(yt, yp)
    print(f"  [{name}] n={len(rows)}  macro-F1={macro:.4f}  acc={acc:.4f}  "
          f"| F1(faithful=1)={stats[1]['f1']:.3f} F1(halluc=0)={stats[0]['f1']:.3f}")
    return dict(n=len(rows), macro_f1=macro, accuracy=acc, per_class=stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    data = json.load(open(DATA))
    prefix = get_instruction_prefix()
    print(f"[{args.tag}] model={args.model}")
    print(f"[{args.tag}] {len(data)} rows; instruction prefix {len(prefix)} chars")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Gemma3 is an image-text-to-text model; load as such (text-only inference).
    t0 = time.time()
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
    model.eval()
    print(f"[{args.tag}] model loaded in {time.time()-t0:.1f}s")

    # Build chat prompts
    prompts = []
    for r in data:
        msg = [{"role": "user", "content": build_user_msg(prefix, r.get("context", "[NULL]"),
                                                          r.get("prompt_bn", ""), r.get("response_bn", ""))}]
        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))

    preds, raw_outputs, parse_ok = [], [], []
    bs = args.batch_size
    t0 = time.time()
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for t in texts:
            p, ok = parse_verdict(t)
            preds.append(p); parse_ok.append(ok); raw_outputs.append(t.strip()[:400])
        print(f"[{args.tag}] {min(i+bs,len(prompts))}/{len(prompts)} done ({time.time()-t0:.0f}s)", flush=True)

    # Reports
    print(f"\n===== {args.tag} =====")
    all_rep = subset_report("ALL", data, preds)
    cb_rows = [r for r in data if str(r.get("context", "")).strip() == "[NULL]"]
    cb_idx = [i for i, r in enumerate(data) if str(r.get("context", "")).strip() == "[NULL]"]
    gr_rows = [r for r in data if str(r.get("context", "")).strip() != "[NULL]"]
    gr_idx = [i for i, r in enumerate(data) if str(r.get("context", "")).strip() != "[NULL]"]
    cb_rep = subset_report("CLOSED-BOOK (C1 proxy)", cb_rows, [preds[i] for i in cb_idx])
    gr_rep = subset_report("GROUNDED", gr_rows, [preds[i] for i in gr_idx])
    n_bad = sum(1 for ok in parse_ok if not ok)
    print(f"  parse fallbacks (no explicit FINAL): {n_bad}/{len(preds)}")

    result = dict(tag=args.tag, model=args.model, n=len(data),
                  overall=all_rep, closed_book=cb_rep, grounded=gr_rep,
                  parse_fallbacks=n_bad,
                  predictions=[dict(idx=i, label=data[i]["label"], pred=preds[i],
                                    parsed=parse_ok[i], out=raw_outputs[i]) for i in range(len(data))])
    json.dump(result, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"[{args.tag}] wrote {args.out}")


if __name__ == "__main__":
    main()
