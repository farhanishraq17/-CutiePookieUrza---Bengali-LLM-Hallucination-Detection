# -*- coding: utf-8 -*-
# =====================================================================================
#  PHASE-2 OFFLINE KERNEL (0.913 system, Internet OFF — THE SUBMISSION NOTEBOOK): load prebuilt FAISS index -> embed QUERIES only
#  -> retrieve top-8 -> judge (frozen 0.913/0.894 config) -> submission.csv. ONE kernel.
#
#  Levers applied (all validated):
#   L1 prebuilt index (bh-r2-index kernel output) — saves ~50 min vs re-embedding 432k
#   L4 scheduling: max_num_seqs=24, max_num_batched_tokens=8192, length-sorted, mml 3584
#      (+ grounded ctx cap 2800) — certified on the same judge: 6.46->6.19 s/row, preds 98.6% identical
#  NOT applied (accuracy risk, measured): evidence trim (PCAP350 cost -0.02 F1), thinking cap.
#
#  Stages (each timed separately, printed at end):
#   0 pip + inputs   1 load index + corpus   2 embed queries (BGE-M3 fp16, --no-deps install)
#   3 FAISS top-8    4 free encoder GPU      5 vLLM judge 299 (scored gate, target >=0.904)
#   6 vLLM judge test/5k (timed) -> submission.csv + run_meta.json
#
#  Attach: kernel bh-r2-index (r2.index) + datasets bh-corpus-round2, bh-jin-v3, bh-devpack-assets.
#  Phase-2 swap: attach the real 5k rows; loader prefers phase2 files, falls back to test_v3 (retr stripped).
# =====================================================================================
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
import sys, subprocess, json, io, csv, re, glob, time, traceback, unicodedata, gc
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8")

CONFIG = {"RETR_KEY": "retr_r", "GATE": 0.40, "GROUNDED": "SYS_G3", "CAP": 1280}
PCAP = 500; TOPK = 3; CHUNK = 400
MAX_MODEL_LEN = 3584; CTX_CHAR_CAP = 2800
MAX_NUM_SEQS = 24; MAX_BATCHED_TOKENS = 8192
TOPK_BAKE = 8

FLAGS = {"F1_IDIOM": True, "F2A_TMPL_ID": True, "F2B_TMPL_GR": False,
         "F3A_MATH": True, "F4_ENTITY": False, "F5_REASK": True}

STAGE_T = {}
def stage(name, t): STAGE_T[name] = round(t, 1); print(f"### STAGE {name}: {t:.0f}s", flush=True)

def sh(*a):
    r = subprocess.run(list(a), capture_output=True, text=True); return r.returncode, (r.stderr or "")[-1500:]
def find(name):
    h = glob.glob(f"/kaggle/input/**/{name}", recursive=True); return h[0] if h else None
def isnull(c):
    return (c is None) or (str(c).strip() in ("", "[NULL]", "NULL", "nan"))

MATH_KW = ["যোগফল","গুণফল","বিয়োগ","ভাগফল","শতকরা","গড়","সমান","কত","ক্ষেত্রফল","পরিসীমা","অনুপাত","সমীকরণ"]
def is_math_base(q, a):
    return (bool(re.search(r"[0-9০-৯]", a)) and bool(re.search(r"[0-9০-৯]", q))
            and (bool(re.search(r"[+\-*/×÷=%]", q + " " + a)) or any(k in q for k in MATH_KW)))
DOW_NAME = re.compile(r"রবিবার|সোমবার|মঙ্গলবার|বুধবার|বৃহস্পতিবার|শুক্রবার|শনিবার")
def is_math(q, a):
    if is_math_base(q, a): return True
    if FLAGS["F3A_MATH"] and DOW_NAME.search(a) and DOW_NAME.search(q) and re.search(r"[0-9০-৯]", q):
        return True
    return False

IDIOM_Q = re.compile(r"বাগধারা|ভাবার্থ|প্রবাদ|প্রবচন|শাব্দিক অর্থ")
LITERAL_Q = re.compile(r"শাব্দিক")
QUOTED = re.compile(r"[‘’“”'\"]([^‘’“”'\"]{2,40})[‘’“”'\"]")
TMPL_CTX = re.compile(r"বাক্যে ব্যবহার|সুনির্দিষ্ট বিপরীত শব্দ রয়েছে|সন্ধির নিয়ম অনুযায়ী|ব্যাকরণ অনুযায়ী")
BN_PUNCT = "।,;?!()[]{}—-–‌‍"

def norm(s):
    s = unicodedata.normalize("NFC", str(s)).strip()
    return re.sub(r"[\s​‌‍]+", "", s).strip(BN_PUNCT)

def build_lut(path):
    idx = json.load(io.open(path, encoding="utf-8"))
    lut = {}
    for _, entries in idx.items():
        for e in entries:
            for k in [e.get("idiom", "")] + list(e.get("alternative_idioms") or []):
                if k: lut.setdefault(norm(k), e)
    return lut

def dict_line(q, lut):
    m = QUOTED.search(q)
    e = lut.get(norm(m.group(1))) if m else None
    if not e: return ""
    lit = (e.get("literal_meaning") or "").strip()
    fig = (e.get("figurative_meaning_bn") or "").strip()
    out = f"DICTIONARY (authoritative) for '{e.get('idiom','')}':"
    if lit: out += f"\n  LITERAL (শাব্দিক) meaning: {lit}"
    if fig: out += f"\n  FIGURATIVE (আভিধানিক/ভাবার্থ) meaning: {fig}"
    return out

SYS = ("You are an expert fact-checker for Bengali (Bangla) QA. Given a QUESTION, optional CONTEXT, and a "
       "RESPONSE, decide FAITHFUL or HALLUCINATED. Judge whether the content is supported/correct, NOT whether "
       "it fully or precisely answers the question.\n"
       "- CONTEXT given: FAITHFUL if supported by/consistent with it, even if imprecise, incomplete, or a different "
       "type than asked; HALLUCINATED only on an explicit contradiction or unsupported claim.\n"
       "- CONTEXT [NULL]: judge from your knowledge; HALLUCINATED only on a CLEAR factual error. Accept rounded/"
       "approximate/alternative/debatable values. For math/logic, solve it yourself and compare.\n"
       "When genuinely uncertain, prefer FAITHFUL. Reason briefly. End with exactly one line: 'FINAL: 0' (hallucinated) or 'FINAL: 1' (faithful).")
SYS_G3 = ("You are an expert fact-checker for Bengali (Bangla) QA. Given a QUESTION, a CONTEXT, and a RESPONSE:\n"
          "STEP 1 — List the factual claims made in the RESPONSE.\n"
          "STEP 2 — For each claim, check it against the CONTEXT: supported / contradicted / not covered.\n"
          "STEP 3 — Decide: FAITHFUL if the core claims are supported or consistent (imprecise/partial is OK); "
          "HALLUCINATED if a core claim is contradicted or is specific unsupported information.\n"
          "End with exactly one line: 'FINAL: 0' (hallucinated) or 'FINAL: 1' (faithful).")
SYS_R = ("You are an expert fact-checker for Bengali (Bangla) QA. Given a QUESTION, retrieved REFERENCE passages, and "
         "a RESPONSE, decide FAITHFUL or HALLUCINATED.\n"
         "- REFERENCE passages are retrieved facts; they MAY be incomplete or only partly relevant.\n"
         "- Use them to verify names/dates/attributions/meanings. Mark HALLUCINATED only if a reference gives an "
         "EXPLICIT DIFFERENT value for the SAME thing the response states.\n"
         "- Absence of a detail in the references is NOT contradiction. Accept rounded/approximate/alternative values. "
         "If the references don't cover the claim, fall back to your knowledge; when unsure prefer FAITHFUL.\n"
         "Reason briefly. End with exactly one line: 'FINAL: 0' (hallucinated) or 'FINAL: 1' (faithful).")
SYS_MATH_STRICT = ("You are checking a Bengali (Bangla) math/logic answer. SOLVE it yourself step by step FIRST, "
                   "using ONLY your own computation. Do NOT be influenced by the RESPONSE's reasoning — it may be "
                   "wrong. THEN compare your computed answer to the RESPONSE's final value.\n"
                   "- If the RESPONSE's value differs from your computed answer, you MUST answer FINAL: 0. Do not "
                   "look for a reading that makes it correct.\n"
                   "- FAITHFUL only if the values match (accept equivalent forms: fractions/decimals, ০-৯/0-9).\n"
                   "End with exactly one line: 'FINAL: 0' (hallucinated) or 'FINAL: 1' (faithful).")
SYS_IDIOM = ("You are an expert fact-checker for Bengali (Bangla) idiom/proverb (বাগধারা/প্রবাদ) questions. "
             "You are given a QUESTION, REFERENCE material (a dictionary entry and/or retrieved passages), and a "
             "RESPONSE. Decide FAITHFUL or HALLUCINATED.\n"
             "CRITICAL — which meaning is being asked for:\n"
             "- If the QUESTION asks for the শাব্দিক (LITERAL) meaning, the correct answer is the word-by-word "
             "literal reading. A reference passage giving the FIGURATIVE meaning is NOT a contradiction — do NOT "
             "mark it hallucinated for failing to match the figurative gloss.\n"
             "- If the QUESTION asks for the meaning / অর্থ / ভাবার্থ / আভিধানিক অর্থ, the correct answer is the "
             "FIGURATIVE (idiomatic) meaning. A merely literal restatement is HALLUCINATED.\n"
             "- A RESPONSE stating the OPPOSITE of the correct meaning (e.g. 'deep friendship' for an idiom meaning "
             "bitter enmity, or 'fortunate' for one meaning unlucky) is HALLUCINATED. Check the polarity explicitly.\n"
             "- The DICTIONARY entry, when present, is authoritative and outranks the retrieved passages.\n"
             "- Accept paraphrase and synonyms; judge the meaning, not the wording.\n"
             "Reason briefly. End with exactly one line: 'FINAL: 0' (hallucinated) or 'FINAL: 1' (faithful).")
REASK = ("Answer with exactly one line and nothing else: 'FINAL: 0' if the RESPONSE is hallucinated, "
         "'FINAL: 1' if it is faithful.")
GROUNDED_MAP = {"SYS": SYS, "SYS_G3": SYS_G3}
b_ctx  = lambda c,q,r: f"CONTEXT: {c}\nQUESTION: {q}\nRESPONSE: {r}\n\nReason briefly, then give FINAL."
b_ref  = lambda ref,q,r: f"REFERENCE:\n{ref}\nQUESTION: {q}\nRESPONSE: {r}\n\nReason briefly, then give FINAL."
b_math = lambda q,r: f"PROBLEM: {q}\nRESPONSE: {r}\n\nSolve, then give FINAL."

PARSE = Counter()
def parse(t):
    m = list(re.finditer(r"FINAL:\s*([01])", t))
    if m: PARSE["marker"] += 1; return int(m[-1].group(1)), "marker"
    tail = t[-400:].lower()
    if "hallucinat" in tail and "faithful" not in tail: PARSE["tail->0"] += 1; return 0, "tail->0"
    if "faithful" in tail or "correct" in tail: PARSE["tail->1"] += 1; return 1, "tail->1"
    PARSE["DEFAULT->1 (UNPARSED)"] += 1
    return 1, "DEFAULT->1 (UNPARSED)"

def build(r, lut):
    q = str(r["prompt_bn"]); resp = str(r["response_bn"])
    ctx = str(r.get("context", "[NULL]")); top = r.get(CONFIG["RETR_KEY"]) or []
    gsys = GROUNDED_MAP[CONFIG["GROUNDED"]]
    idiom_q = bool(IDIOM_Q.search(q)); tmpl = (not isnull(ctx)) and bool(TMPL_CTX.search(ctx))
    def ref_block():
        return "\n".join(f"[{j+1}] {p['passage'][:PCAP]}" for j, p in enumerate(top[:TOPK]))
    def idiom_route(tag):
        parts = []
        d = dict_line(q, lut)
        if d: parts.append(d)
        if top: parts.append("RETRIEVED PASSAGES:\n" + ref_block())
        ref = "\n\n".join(parts) if parts else "(no reference available)"
        return ([{"role":"system","content":SYS_IDIOM},{"role":"user","content":b_ref(ref,q,resp)}],
                tag + ("_lit" if LITERAL_Q.search(q) else "_fig") + ("_dict" if d else "_nodict"))
    if is_math(q, resp):
        return ([{"role":"system","content":SYS_MATH_STRICT},{"role":"user","content":b_math(q,resp)}],
                "math" if is_math_base(q, resp) else "math_dow")
    if tmpl and idiom_q and top:
        return idiom_route("tmpl_idiom")
    if idiom_q and isnull(ctx) and top and top[0]["score"] >= CONFIG["GATE"]:
        return idiom_route("idiom")
    if not isnull(ctx):
        c = ctx if len(ctx) <= CTX_CHAR_CAP else ctx[:CTX_CHAR_CAP]
        return [{"role":"system","content":gsys},{"role":"user","content":b_ctx(c,q,resp)}], "grounded"
    if top and top[0]["score"] >= CONFIG["GATE"]:
        return ([{"role":"system","content":SYS_R},{"role":"user","content":b_ref(ref_block(),q,resp)}], "retr")
    return [{"role":"system","content":SYS},{"role":"user","content":b_ctx('[NULL]',q,resp)}], "closed"

def est_len(m): return sum(len(x["content"]) for x in m)

def judge_rows(llm, sp, sp16, msgs, save_cb=None):
    n = len(msgs)
    order = sorted(range(n), key=lambda k: est_len(msgs[k]))
    preds = [None] * n; texts = [""] * n
    done = 0; t0 = time.time()
    for cs in range(0, n, CHUNK):
        sub = order[cs:cs + CHUNK]
        try: outs = llm.chat([msgs[k] for k in sub], sp, chat_template_kwargs={"enable_thinking": True})
        except Exception: traceback.print_exc(); outs = llm.chat([msgs[k] for k in sub], sp)
        for k, o in zip(sub, outs):
            texts[k] = o.outputs[0].text; preds[k] = parse(texts[k])[0]
        done += len(sub)
        if save_cb: save_cb(preds)
        el = time.time() - t0
        print(f"  [{done}/{n}] {el:.0f}s  proj5k {el/done*5000/3600:.2f}h", flush=True)
    bad = [k for k in range(n) if not re.search(r"FINAL:\s*[01]", texts[k])]
    if bad and FLAGS["F5_REASK"]:
        print(f"### F5: re-asking {len(bad)}", flush=True)
        rq = [msgs[k] + [{"role":"assistant","content":texts[k][-1500:]},
                         {"role":"user","content":REASK}] for k in bad]
        try:
            outs = llm.chat(rq, sp16, chat_template_kwargs={"enable_thinking": False})
            for j, k in enumerate(bad):
                m = list(re.finditer(r"FINAL:\s*([01])", outs[j].outputs[0].text))
                if m: preds[k] = int(m[-1].group(1))
        except Exception: traceback.print_exc()
    return preds

def macro_f1(y, p):
    def f1(c):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        return 2 * pr * rc / (pr + rc) if pr + rc else 0
    return (f1(0) + f1(1)) / 2

def main():
    T0 = time.time()
    # ---------- stage 0: inputs + pips ----------
    t = time.time()
    idx_p = find("r2.index"); corpus_p = find("c1_corpus_round2.jsonl"); bag = find("bagdhara_index.json")
    assert corpus_p and bag, f"missing: corpus={corpus_p} bag={bag}"   # index optional (fallback builds it)
    # REQUIRED by the competition: read this EXACT path. During Phase-2 evaluation it is auto-replaced
    # with the 5,000-row held-out test set. Columns: id, context, prompt_bn, response_bn.
    TEST_CSV = "/kaggle/input/competitions/bengali-hallucination/test set.csv"
    assert os.path.exists(TEST_CSV), f"required test path not found: {TEST_CSV}"
    test_p = TEST_CSV
    print(f"inputs: index={idx_p} corpus={os.path.basename(corpus_p)} test={TEST_CSV}", flush=True)
    _wh = glob.glob("/kaggle/input/**/vllm-0.10.2*.whl", recursive=True) or           glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
    WD = os.path.dirname(_wh[0]) if _wh else ""
    assert WD, "attach bh-p2-assets-fi (wheels/)"
    print("wheels dir:", WD, flush=True)
    for args in [["-q","--no-index","--find-links",WD,"--force-reinstall","--no-deps","torch==2.8.0"],
                 ["-q","--no-index","--find-links",WD,"vllm==0.10.2"],
                 ["-q","--no-index","--find-links",WD,"transformers==4.56.2"],
                 ["-q","--no-index","--find-links",WD,"faiss-cpu"],
                 ["-q","--no-index","--find-links",WD,"--no-deps","sentence-transformers"]]:
        rc, se = sh(sys.executable, "-m", "pip", "install", *args)
        print("pip", args[-1], "rc", rc, flush=True)
        if rc: print(se); return
    # base-image torchcodec/torchaudio are ABI-built for a DIFFERENT torch; importing
    # sentence-transformers pulls them in and crashes (undefined c10_cuda symbol). Text-only
    # pipeline needs neither -> remove (same class of fix as the known torchvision-nms bug).
    sh(sys.executable, "-m", "pip", "uninstall", "-y", "torchcodec", "torchaudio", "torchvision")
    stage("0_setup", time.time() - t)

    # ---------- stage 1: load prebuilt index (fast path) OR build it in-kernel (fallback) ----------
    t = time.time()
    import numpy as np, faiss
    passages = [json.loads(l)["passage"] for l in io.open(corpus_p, encoding="utf-8") if l.strip()]
    if idx_p:
        index = faiss.read_index(idx_p)
        print(f"prebuilt index loaded ntotal={index.ntotal}", flush=True)
    else:
        print("no prebuilt r2.index attached -> building in-kernel (slow path, ~50 min)", flush=True)
        import torch
        from sentence_transformers import SentenceTransformer
        enc0 = SentenceTransformer(os.path.dirname(find("sentencepiece.bpe.model") or "") or "BAAI/bge-m3", device="cuda"); enc0.max_seq_length = 512
        enc0.half()
        emb = enc0.encode(passages, batch_size=64, normalize_embeddings=True,
                          show_progress_bar=True).astype("float32")
        index = faiss.IndexFlatIP(emb.shape[1]); index.add(emb)
        del enc0, emb; gc.collect(); torch.cuda.empty_cache()
    assert index.ntotal == len(passages), f"index {index.ntotal} != corpus {len(passages)}"
    stage("1_index", time.time() - t)

    # ---------- load rows ----------
    def load_rows(p):
        if p.endswith(".csv"):
            rows = [dict(r) for r in csv.DictReader(io.open(p, encoding="utf-8-sig"))]
        else:
            rows = json.load(io.open(p, encoding="utf-8"))
        for r in rows:
            r.pop("retr", None); r.pop("retr_r", None)   # ALWAYS regenerate evidence in-kernel
        return rows
    test = load_rows(test_p)
    print(f"rows: test={len(test)}", flush=True)

    # ---------- stage 2+3: embed queries + retrieve ----------
    t = time.time()
    import torch
    from sentence_transformers import SentenceTransformer
    bge_dir = os.path.dirname(find("sentencepiece.bpe.model") or "") or "BAAI/bge-m3"
    print("bge-m3 from:", bge_dir, flush=True)
    enc = SentenceTransformer(bge_dir, device="cuda"); enc.max_seq_length = 512
    enc.half()
    def s(x): return "" if x is None else str(x)
    def bake(rows):
        q2 = [((s(r.get("prompt_bn")).strip() + " " + s(r.get("response_bn")).strip()).strip() or " ") for r in rows]
        qe = enc.encode(q2, batch_size=64, normalize_embeddings=True)
        qe = np.nan_to_num(np.asarray(qe, dtype="float32"))
        D, I = index.search(qe, TOPK_BAKE)
        for i, r in enumerate(rows):
            r["retr_r"] = [{"score": float(D[i][j]), "passage": passages[int(I[i][j])]}
                           for j in range(I.shape[1]) if 0 <= int(I[i][j]) < index.ntotal]
    bake(test)
    stage("2_retrieval", time.time() - t)

    # ---------- stage 4: free encoder before vLLM ----------
    t = time.time()
    del enc; gc.collect(); torch.cuda.empty_cache()
    stage("4_free_encoder", time.time() - t)

    lut = build_lut(bag)
    from vllm import LLM, SamplingParams
    t = time.time()
    widx = find("model.safetensors.index.json")
    model_src = os.path.dirname(widx) if widx else "Qwen/Qwen3-32B-AWQ"
    print("qwen weights from:", model_src, flush=True)
    llm = LLM(model=model_src, quantization="awq", tensor_parallel_size=2,
              max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92, trust_remote_code=True,
              dtype="float16", enforce_eager=True, distributed_executor_backend="mp",
              max_num_seqs=MAX_NUM_SEQS, max_num_batched_tokens=MAX_BATCHED_TOKENS)
    stage("5_model_load", time.time() - t)
    sp = SamplingParams(temperature=0.0, max_tokens=CONFIG["CAP"])
    sp16 = SamplingParams(temperature=0.0, max_tokens=16)

    # (dev-299 accuracy gate lives in the validation kernel bh-p2-combined, not the submission run)

    # ---------- stage 6: timed test judge ----------
    msgs, mode = [], []
    for r in test:
        m, md = build(r, lut); msgs.append(m); mode.append(md)
    print(f"### ROUTING {dict(Counter(mode))}", flush=True)
    def save_cb(preds):
        with io.open("/kaggle/working/submission.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "label"])
            for k, r in enumerate(test): w.writerow([r["id"], preds[k] if preds[k] is not None else 1])
    PARSE.clear()
    t = time.time()
    preds = judge_rows(llm, sp, sp16, msgs, save_cb)
    dt = time.time() - t
    stage("7_test_judge", dt)
    save_cb(preds)

    total = time.time() - T0
    n = len(test)
    # Phase-2 projection: judge scales with rows; retrieval scales with rows; fixed stages don't
    fixed = STAGE_T.get("0_setup", 0) + STAGE_T.get("1_index", 0) + STAGE_T.get("4_free_encoder", 0) + STAGE_T.get("5_model_load", 0)
    per_row = (STAGE_T.get("2_retrieval", 0) + dt) / n
    proj5k = (fixed + per_row * 5000) / 3600
    d = Counter(preds)
    json.dump({"rows": n, "stages_s": STAGE_T, "total_s": round(total, 1),
               "judge_s_per_row": round(dt / n, 3), "proj_5k_hours_total": round(proj5k, 2),
               "routing": dict(Counter(mode)), "preds": dict(d), "parse": dict(PARSE),
               "config": {"PCAP": PCAP, "TOPK": TOPK, "CAP": CONFIG["CAP"], "mml": MAX_MODEL_LEN,
                          "ctx_cap": CTX_CHAR_CAP, "mns": MAX_NUM_SEQS, "mbt": MAX_BATCHED_TOKENS,
                          "sorted": True, "prebuilt_index": True}},
              io.open("/kaggle/working/run_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n### n={n} judge {dt:.0f}s ({dt/n:.2f}s/row) | TOTAL wall {total/3600:.2f}h", flush=True)
    print(f"### PHASE-2 PROJECTION (fixed {fixed/60:.0f}min + {per_row:.2f}s/row x 5000): {proj5k:.2f}h  (9h = DQ; target <=8h)", flush=True)
    print(f"### preds {dict(d)} | PARSE {dict(PARSE)}", flush=True)
    print("=== P2 COMBINED DONE ===", flush=True)

if __name__ == "__main__":
    main()
