import json
recs=[r for r in json.load(open("/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs/eval_results/base_scored.json"))["records"] if r["p_faithful"] is not None]
cb=[r for r in recs if r["closed_book"]]
def bucket(rows,name):
    import collections
    b=collections.Counter()
    for r in rows:
        p=r["p_faithful"]
        if p>=0.99: b[">=0.99"]+=1
        elif p>=0.9: b["0.9-0.99"]+=1
        elif p>=0.6: b["0.6-0.9"]+=1
        elif p>=0.4: b["0.4-0.6 (uncertain)"]+=1
        elif p>=0.1: b["0.1-0.4"]+=1
        elif p>=0.01: b["0.01-0.1"]+=1
        else: b["<0.01"]+=1
    n=len(rows)
    print(f"[{name}] n={n}")
    for k in [">=0.99","0.9-0.99","0.6-0.9","0.4-0.6 (uncertain)","0.1-0.4","0.01-0.1","<0.01"]:
        print(f"   {k:22s} {b[k]:3d}  ({100*b[k]/n:.0f}%)")
    ext=sum(1 for r in rows if r["p_faithful"]>=0.99 or r["p_faithful"]<0.01)
    print(f"   -> saturated (>=0.99 or <0.01): {ext}/{n} = {100*ext/n:.0f}%")
    # accuracy among confident-faithful
    conf1=[r for r in rows if r["p_faithful"]>=0.99]
    if conf1:
        acc=sum(1 for r in conf1 if r["label"]==1)/len(conf1)
        print(f"   -> of the {len(conf1)} CONFIDENT-faithful (p>=0.99), actually faithful: {100*acc:.0f}%")
bucket(recs,"ALL"); bucket(cb,"CLOSED-BOOK")
