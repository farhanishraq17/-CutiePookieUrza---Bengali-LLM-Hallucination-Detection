import json, random, sys
sys.path.insert(0,"/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs")
from eval_macro_f1 import macro_f1
d=json.load(open("/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST/lora_runs/eval_results/rag_c1_retrr3.json"))
rows=d["rows"]; n=len(rows)
y=[r["gold"] for r in rows]; b=[r["base"] for r in rows]; g=[r["rag"] for r in rows]
bm,_,_=macro_f1(y,b); gm,_,_=macro_f1(y,g)
print(f"observed: baseline={bm:.4f} rag={gm:.4f} delta={gm-bm:+.4f} (n={n})")
# bootstrap
rng=random.Random(0); deltas=[]
for _ in range(10000):
    idx=[rng.randrange(n) for _ in range(n)]
    yy=[y[i] for i in idx]
    if len(set(yy))<2: continue
    m1,_,_=macro_f1(yy,[b[i] for i in idx]); m2,_,_=macro_f1(yy,[g[i] for i in idx])
    deltas.append(m2-m1)
deltas.sort()
lo=deltas[int(.025*len(deltas))]; hi=deltas[int(.975*len(deltas))]
pgt=sum(1 for x in deltas if x>0)/len(deltas)
print(f"bootstrap 95% CI on delta: [{lo:+.4f}, {hi:+.4f}]   P(delta>0)={pgt:.3f}")
# McNemar exact on correctness flips
fixed=sum(1 for i in range(n) if b[i]!=y[i] and g[i]==y[i])
broke=sum(1 for i in range(n) if b[i]==y[i] and g[i]!=y[i])
from math import comb
N=fixed+broke; k=max(fixed,broke)
p=sum(comb(N,i) for i in range(k,N+1))*2/(2**N)
print(f"McNemar: fixed={fixed} broke={broke} discordant={N}  exact two-sided p={min(p,1.0):.4f}")
