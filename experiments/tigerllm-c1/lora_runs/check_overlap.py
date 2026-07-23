import json
P="/scratch/general/nfs1/u1592009/TimeWarp/FineTune_ICT_FEST"
samples=json.load(open(P+"/competition_data/dataset samples.json"))
print("loading judge_input_test.json (46MB)...")
test=json.load(open(P+"/eval_inputs/judge_input_test.json"))
print("test rows:", len(test), "type:", type(test).__name__)
t0=test[0] if isinstance(test,list) else list(test.values())[0]
print("test row keys:", list(t0.keys()))
for k,v in t0.items():
    print(f"  {k!r}: {str(v)[:180]}")
# overlap on question text
def norm(s): return " ".join(str(s).split())
tq={}
for r in test:
    q=norm(r.get("prompt_bn") or r.get("question") or "")
    tq.setdefault(q,[]).append(r)
hit=0; cb_hit=0
for s in samples:
    q=norm(s.get("prompt_bn"))
    if q in tq:
        hit+=1
        if str(s.get("context","")).strip()=="[NULL]": cb_hit+=1
print(f"\nOVERLAP: {hit}/{len(samples)} labelled rows found in judge_input_test.json")
print(f"   of which closed-book: {cb_hit}")
