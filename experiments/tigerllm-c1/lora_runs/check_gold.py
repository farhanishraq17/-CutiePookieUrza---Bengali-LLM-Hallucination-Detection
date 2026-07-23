import json
data=json.load(open("/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/competition_data/dataset samples.json"))
cb=[r for r in data if str(r.get("context","")).strip()=="[NULL]"]
gr=[r for r in data if str(r.get("context","")).strip()!="[NULL]"]
for name,rows in [("ALL",data),("CLOSED-BOOK",cb),("GROUNDED",gr)]:
    n=len(rows); g1=sum(1 for r in rows if r["label"]==1)
    print(f"{name}: n={n} gold_faithful={g1} ({100*g1/n:.1f}%) gold_halluc={n-g1} ({100*(n-g1)/n:.1f}%)")
base=json.load(open("/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs/eval_results/base.json"))
cb_idx=set(i for i,r in enumerate(data) if str(r.get("context","")).strip()=="[NULL]")
p=[x for x in base["predictions"] if x["idx"] in cb_idx]
print(f"BASE closed-book: pred_faithful={sum(1 for x in p if x['pred']==1)}/{len(p)} vs gold_faithful={sum(1 for x in p if x['label']==1)}/{len(p)}")
