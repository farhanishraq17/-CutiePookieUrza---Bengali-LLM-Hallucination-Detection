#!/usr/bin/env python
"""Threshold calibration on P(faithful) with 5-fold CV (honest, out-of-fold) reporting."""
import json, random, sys
sys.path.insert(0, "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs")
from eval_macro_f1 import macro_f1

R = "/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs/eval_results"
recs = json.load(open(R + "/base_scored.json"))["records"]
for r in recs:
    if r["p_faithful"] is None:          # fall back to the greedy verdict
        r["p_faithful"] = 1.0 if r["greedy_pred"] == 1 else 0.0

GRID = [i / 200.0 for i in range(1, 200)]        # 0.005 .. 0.995

def preds_at(rows, thr):
    return [1 if r["p_faithful"] >= thr else 0 for r in rows]

def best_thr(rows):
    best, bt = -1, 0.5
    for t in GRID:
        m, _, _ = macro_f1([r["label"] for r in rows], preds_at(rows, t))
        if m > best: best, bt = m, t
    return bt, best

def cv_report(rows, name, k=5, seed=0):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    oof = {}
    thrs = []
    for f in range(k):
        test_i = folds[f]
        train_i = [i for i in idx if i not in set(test_i)]
        t, _ = best_thr([rows[i] for i in train_i])
        thrs.append(t)
        for i in test_i:
            oof[i] = 1 if rows[i]["p_faithful"] >= t else 0
    y = [rows[i]["label"] for i in range(len(rows))]
    p = [oof[i] for i in range(len(rows))]
    m, acc, st = macro_f1(y, p)
    # reference points
    m05, acc05, _ = macro_f1(y, preds_at(rows, 0.5))
    bt, bm = best_thr(rows)
    rate = 100 * sum(p) / len(p)
    print(f"\n=== {name} (n={len(rows)}) ===")
    print(f"  default argmax (thr=0.5):     macro-F1={m05:.4f}  acc={acc05:.4f}")
    print(f"  CV-honest tuned threshold:    macro-F1={m:.4f}  acc={acc:.4f}   <-- honest")
    print(f"     fold thresholds={[round(t,3) for t in thrs]}  pred_faithful_rate={rate:.0f}%  "
          f"(gold {100*sum(y)/len(y):.0f}%)")
    print(f"     per-class: F1(faithful)={st[1]['f1']:.3f}  F1(halluc)={st[0]['f1']:.3f}")
    print(f"  in-sample best (optimistic):  macro-F1={bm:.4f} @ thr={bt:.3f}")
    return m

cb = [r for r in recs if r["closed_book"]]
gr = [r for r in recs if not r["closed_book"]]
cv_report(recs, "ALL")
cv_report(cb, "CLOSED-BOOK (C1 proxy)")
cv_report(gr, "GROUNDED")
# stability across seeds for the C1 number
ms = [cv_report(cb, f"CLOSED-BOOK seed={s}", seed=s) for s in (1, 2, 3)]
print(f"\nC1 CV-honest across seeds 0-3: mean={sum(ms)/len(ms):.4f}")
