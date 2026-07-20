# -*- coding: utf-8 -*-
# Phase-2 OFFLINE asset builder (farhanishraqq): downloads everything the offline kernel needs
# so it can run with Internet OFF. CPU-only. Output attached to the Phase-2 kernel via kernel_sources.
#   wheels/   : pinned pip stack (vllm 0.10.2, torch 2.8.0+cu128, transformers 4.56.2,
#               faiss-cpu, sentence-transformers) for `pip install --no-index --find-links`
#   bge-m3/   : BAAI/bge-m3 encoder snapshot (retrieval encoder, ~2.3GB)
import subprocess, sys, os, time
t0=time.time()
os.makedirs("/kaggle/working/wheels", exist_ok=True)
def dl(*pkgs, extra=()):
    cmd=[sys.executable,"-m","pip","download","-d","/kaggle/working/wheels",*extra,*pkgs]
    r=subprocess.run(cmd,capture_output=True,text=True)
    print("download",pkgs,"rc",r.returncode,flush=True)
    if r.returncode: print((r.stderr or "")[-1500:],flush=True)
# torch cu128 stack (binary-only, from the pytorch index)
dl("torch==2.8.0","torchvision==0.23.0",extra=("--index-url","https://download.pytorch.org/whl/cu128","--no-deps"))
# vllm + deps resolved for this python/platform
dl("vllm==0.10.2")
dl("transformers==4.56.2")
dl("faiss-cpu")
dl("sentence-transformers",extra=("--no-deps",))
n=len(os.listdir("/kaggle/working/wheels")); sz=sum(os.path.getsize(f"/kaggle/working/wheels/{f}") for f in os.listdir("/kaggle/working/wheels"))/2**30
print(f"wheels: {n} files {sz:.2f} GiB",flush=True)
from huggingface_hub import snapshot_download
p=snapshot_download("BAAI/bge-m3", local_dir="/kaggle/working/bge-m3", local_dir_use_symlinks=False)
print("bge-m3 ->",p,flush=True)
print(f"=== P2 ASSETS DONE {time.time()-t0:.0f}s ===",flush=True)
