#!/usr/bin/env python
"""Honest analysis of the RAG sweep: selection-CV + bootstrap CIs."""
import json, random, sys
from math import comb
sys.path.insert(0, "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs")
from eval_macro_f1 import macro_f1

D = json.load(open("/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs/eval_results/sweep_rag.json"))
y, res, n = D["gold"], D["results"], D["n"]
names = list(res.keys())
null = res["null"]["preds"]

print(f"n={n}  gold_faithful={sum(y)} ({100*sum(y)/n:.0f}%)\n")
print("=== full sweep (in-sample, OPTIMISTIC for the winner) ===")
for name in sorted(names, key=lambda x: -res[x]["macro_f1"]):
    d = res[name]
    print(f"  {name:12s} macro-F1={d['macro_f1']:.4f}  acc={d['acc']:.4f}  "
          f"F1(halluc)={d['f1_halluc']:.3f}  pred1={d['pred1']}/{n}  "
          f"delta_vs_null={d['macro_f1']-res['null']['macro_f1']:+.4f}")

# ---- selection-CV: honest estimate of the *procedure* "pick best config on train, use on test"
def sel_cv(k=5, seed=0):
    idx = list(range(n)); random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    oof, picks = {}, []
    for f in range(k):
        te = set(folds[f]); tr = [i for i in idx if i not in te]
        best, bn = -1, None
        for name in names:
            if name == "null": continue
            m, _, _ = macro_f1([y[i] for i in tr], [res[name]["preds"][i] for i in tr])
            if m > best: best, bn = m, name
        picks.append(bn)
        for i in te: oof[i] = res[bn]["preds"][i]
    m, acc, st = macro_f1(y, [oof[i] for i in range(n)])
    return m, acc, picks

print("\n=== selection-CV (honest: config chosen on train folds only) ===")
ms = []
for s in range(5):
    m, acc, picks = sel_cv(seed=s)
    ms.append(m)
    print(f"  seed{s}: macro-F1={m:.4f} acc={acc:.4f}  picks={picks}")
print(f"  -> mean honest macro-F1 of 'pick-best-RAG-config' = {sum(ms)/len(ms):.4f}")
nm, _, _ = macro_f1(y, null)
print(f"  -> null (closed-book) baseline               = {nm:.4f}")
print(f"  -> honest gain from retrieval                = {sum(ms)/len(ms)-nm:+.4f}")

# ---- bootstrap + McNemar for the single best config
best_name = max((x for x in names if x != "null"), key=lambda x: res[x]["macro_f1"])
bp = res[best_name]["preds"]
rng = random.Random(0); deltas = []
for _ in range(10000):
    ix = [rng.randrange(n) for _ in range(n)]
    yy = [y[i] for i in ix]
    if len(set(yy)) < 2: continue
    m1, _, _ = macro_f1(yy, [null[i] for i in ix]); m2, _, _ = macro_f1(yy, [bp[i] for i in ix])
    deltas.append(m2 - m1)
deltas.sort()
lo, hi = deltas[int(.025*len(deltas))], deltas[int(.975*len(deltas))]
fixed = sum(1 for i in range(n) if null[i] != y[i] and bp[i] == y[i])
broke = sum(1 for i in range(n) if null[i] == y[i] and bp[i] != y[i])
N = fixed + broke; kk = max(fixed, broke)
p = min(sum(comb(N, i) for i in range(kk, N+1)) * 2 / (2**N), 1.0)
print(f"\n=== best single config: {best_name} vs null ===")
print(f"  delta={res[best_name]['macro_f1']-nm:+.4f}  bootstrap 95% CI=[{lo:+.4f},{hi:+.4f}]  "
      f"P(delta>0)={sum(1 for x in deltas if x>0)/len(deltas):.3f}")
print(f"  McNemar: fixed={fixed} broke={broke} p={p:.4f}")

# ---- retriever main effect (average over k), a more robust read than picking one cell
for f in ("retr", "retr_r", "union"):
    cells = [res[x]["macro_f1"] for x in names if res[x]["field"] == f]
    if cells: print(f"  mean macro-F1 over k for {f:6s}: {sum(cells)/len(cells):.4f}  (n_cfg={len(cells)})")
