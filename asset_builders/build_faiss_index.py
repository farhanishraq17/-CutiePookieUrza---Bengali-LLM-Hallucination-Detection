# -*- coding: utf-8 -*-
# LEVER 1 (0.913 Phase-2 plan): pre-build the round-2 FAISS index ONCE and save it as kernel
# output. The Phase-2 combined kernel then loads this index + embeds only the ~5k QUERIES
# (minutes) instead of re-embedding 432k passages (~50 min). Zero accuracy cost — identical
# vectors (same BGE-M3 fp16, batch 64, normalized, max_seq 512 as the parity-verified bake).
# Attach: bh-corpus-round2. Output: r2.index + r2_index_manifest.json. GPU T4x2, ~55 min.
import sys, subprocess, io, os, json, glob, time, hashlib
sys.stdout.reconfigure(encoding="utf-8")

def sh(*a):
    r = subprocess.run(list(a), capture_output=True, text=True); return r.returncode, (r.stderr or "")[-1800:]
def find(name):
    h = glob.glob(f"/kaggle/input/**/{name}", recursive=True); return h[0] if h else None

def main():
    corpus_p = find("c1_corpus_round2.jsonl"); assert corpus_p, "attach bh-corpus-round2"
    for pkg in ["sentence-transformers", "faiss-cpu"]:
        rc, se = sh(sys.executable, "-m", "pip", "install", "-q", pkg); print("install", pkg, rc, flush=True)
        if rc: print(se)
    import numpy as np, faiss, torch
    from sentence_transformers import SentenceTransformer

    corpus = [json.loads(l) for l in io.open(corpus_p, encoding="utf-8") if l.strip()]
    passages = [c["passage"] for c in corpus]
    nmeta = len(passages)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 7, "need T4x2"
    print(f"corpus={nmeta} GPU={torch.cuda.get_device_name(0)}", flush=True)

    enc = SentenceTransformer("BAAI/bge-m3", device="cuda"); enc.max_seq_length = 512
    enc.half()   # identical to the 0.890/0.894/0.913 bakes

    t0 = time.time()
    emb = enc.encode(passages, batch_size=64, normalize_embeddings=True,
                     show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1]); index.add(emb)
    dt = time.time() - t0
    print(f"index built ntotal={index.ntotal} dim={emb.shape[1]} in {dt:.0f}s", flush=True)
    assert index.ntotal == nmeta

    faiss.write_index(index, "/kaggle/working/r2.index")
    # manifest ties the index to the exact corpus file (row order = corpus line order)
    h = hashlib.md5()
    with io.open(corpus_p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    json.dump({"ntotal": int(index.ntotal), "dim": int(emb.shape[1]),
               "corpus_file": "c1_corpus_round2.jsonl", "corpus_md5": h.hexdigest(),
               "encoder": "BAAI/bge-m3 fp16 bs64 norm max_seq512", "embed_seconds": dt},
              io.open("/kaggle/working/r2_index_manifest.json", "w", encoding="utf-8"), indent=1)
    sz = os.path.getsize("/kaggle/working/r2.index") / 2**30
    print(f"wrote r2.index ({sz:.2f} GiB) + manifest", flush=True)
    print("=== R2 INDEX DONE ===", flush=True)

if __name__ == "__main__":
    main()
