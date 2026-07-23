#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract LiveMCQ BCS solution PDFs -> structured Q&A JSONL.
PyMuPDF gives logical-order Bengali directly, so no visual reorder needed.
Cleanups: collapse doubled matras, strip LiveMCQ chrome, parse Q/options/answer.

PROVENANCE SCRIPT — documents how the `bcs` band (4,508 passages from 39 LiveMCQ exams, BCS 10th-49th)
was extracted; it is NOT part of the inference kernel and is not run on Kaggle. Paths are hardcoded to
the local source tree — pass your own PDF directory before running. Note that an earlier BCS bank
required a full glyph-level decoder because the PDF used visual-order font scrambling; these LiveMCQ
PDFs do not, which is why PyMuPDF alone suffices here. See docs/ASSETS.md.
"""
import sys, os, re, json, glob
import fitz  # pymupdf

BENG = r'ঀ-৿'

# matras/signs that the LiveMCQ font sometimes emits doubled
DOUBLABLE = "ািীুূৃেৈোৌৗ"

def collapse_doubled(t):
    # any run of the SAME matra -> one (legit consecutive identical matras don't occur in Bangla)
    return re.sub('([' + DOUBLABLE + '])\\1+', r'\1', t)

def join_linebreaks(t):
    # mid-word break between two Bangla chars -> join no space; other breaks -> space
    t = re.sub(f'(?<=[{BENG}])\\n(?=[{BENG}])', '', t)
    t = t.replace('\n', ' ')
    return re.sub(r'[ \t]+', ' ', t).strip()

CHROME = re.compile(
    r'(Live MCQ Analytics.*?$)|(ব্যাখ্যা:.*?ইন্সটল করুন।?)|'
    r'(এই প্রশ্ন সহ.*?ইন্সটল করুন।?)|(অ্যাপ ইন্সটল করুন।?)',
    re.M | re.S)

# running header/footer that leaks on page breaks: URL, timestamp, "যোগাযোগ করুন",
# running title "<n>তম বিসিএস ... Live MCQ™", and page counter "17/76"
FOOTER = [
    re.compile(r'https?://\S+'),
    re.compile(r'\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}\s*[AP]M'),
    re.compile(r'যোগাযোগ করুন'),
    re.compile(r'[০-৯\d]+\s*ত?ম\s*বিসিএস[^\n]*?Live MCQ™?'),
    re.compile(r'\b\d{1,3}/\d{2,3}\b'),
]

def strip_footer(t):
    for rx in FOOTER:
        t = rx.sub(' ', t)
    return t

# a question block: "প্রশ্ন <num>. <body>" up to the next "প্রশ্ন" or end
Q_SPLIT = re.compile(r'প্রশ্ন\s*([০-৯\d]+)\s*[.।]\s*')
OPT = re.compile(r'([কখগঘ])\)\s*')
ANS = re.compile(r'সঠিক\s*উত্তর\s*[:：]\s*')

def parse_pdf(path):
    doc = fitz.open(path)
    raw = "\n".join(doc[p].get_text() for p in range(len(doc)))
    doc.close()
    raw = collapse_doubled(raw)
    raw = CHROME.sub('\n', raw)
    raw = strip_footer(raw)

    parts = Q_SPLIT.split(raw)  # [pre, num, body, num, body, ...]
    out = []
    for i in range(1, len(parts) - 1, 2):
        qnum = parts[i]
        body = parts[i + 1]
        # answer
        am = ANS.search(body)
        answer = ""
        if am:
            answer = join_linebreaks(body[am.end():]).split('  ')[0]
            answer = re.split(r'প্রশ্ন|Live MCQ', answer)[0].strip()
            body_q = body[:am.start()]
        else:
            body_q = body
        # options
        opts = {}
        om = list(OPT.finditer(body_q))
        stem = join_linebreaks(body_q[:om[0].start()]) if om else join_linebreaks(body_q)
        for j, m in enumerate(om):
            end = om[j + 1].start() if j + 1 < len(om) else len(body_q)
            opts[m.group(1)] = join_linebreaks(body_q[m.end():end])
        if stem and answer:
            out.append({"qnum": qnum, "question": stem, "options": opts,
                        "answer": answer, "source": os.path.basename(path)})
    return out

if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob("*বিসিএস*.pdf"))
    allq = []
    for p in paths:
        qs = parse_pdf(p)
        allq.extend(qs)
        print(f"{os.path.basename(p)[:30]:32s} -> {len(qs)} Q&A", file=sys.stderr)
    with open("bcs_parsed.jsonl", "w", encoding="utf-8") as f:
        for q in allq:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"TOTAL {len(allq)} Q&A -> bcs_parsed.jsonl", file=sys.stderr)
