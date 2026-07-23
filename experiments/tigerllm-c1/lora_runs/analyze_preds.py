import json
R="/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs/eval_results"
base=json.load(open(R+"/base.json"))
tuned=json.load(open(R+"/tiger_lora.json"))
def dist(res, name):
    P=res["predictions"]
    cb=[p for p in P if True]
    def sub(pred_list, label):
        n=len(pred_list); p1=sum(1 for p in pred_list if p["pred"]==1)
        return f"n={n} pred1={p1}({100*p1/n:.0f}%) pred0={n-p1}({100*(n-p1)/n:.0f}%)"
    # closed-book indices
    data=json.load(open("/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/competition_data/dataset samples.json"))
    cb_idx=set(i for i,r in enumerate(data) if str(r.get("context","")).strip()=="[NULL]")
    allp=P; cbp=[p for p in P if p["idx"] in cb_idx]
    gold1=sum(1 for p in P if p["label"]==1)
    print(f"[{name}] ALL {sub(allp,1)} | CLOSED-BOOK {sub(cbp,1)} | gold pred1-rate ALL={gold1}/{len(P)}")
dist(base,"base"); dist(tuned,"tuned")
# flips on closed-book
data=json.load(open("/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/competition_data/dataset samples.json"))
cb_idx=[i for i,r in enumerate(data) if str(r.get("context","")).strip()=="[NULL]"]
bp={p["idx"]:p for p in base["predictions"]}; tp={p["idx"]:p for p in tuned["predictions"]}
c2w=w2c=0
for i in cb_idx:
    g=bp[i]["label"]; bcorrect=(bp[i]["pred"]==g); tcorrect=(tp[i]["pred"]==g)
    if bcorrect and not tcorrect: c2w+=1
    if tcorrect and not bcorrect: w2c+=1
print(f"closed-book flips: base_correct->tuned_wrong={c2w}  base_wrong->tuned_correct={w2c}")
# sample base outputs length vs tuned
import statistics
bl=statistics.mean(len(p["out"]) for p in base["predictions"])
tl=statistics.mean(len(p["out"]) for p in tuned["predictions"])
print(f"mean output chars: base={bl:.0f} tuned={tl:.0f}")
print("--- 3 example tuned outputs ---")
for p in tuned["predictions"][:3]:
    print(f"  idx{p['idx']} gold={p['label']} pred={p['pred']} out={p['out'][:60]!r}")
print("--- 3 example base outputs ---")
for p in base["predictions"][:3]:
    print(f"  idx{p['idx']} gold={p['label']} pred={p['pred']} out={p['out'][:80]!r}")
