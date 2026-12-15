#!/usr/bin/env python3
# word error rate of a standin/transcripts_<tag>.tsv against eval/standin/manifest.csv's spoken text, overall and by condition
# usage: wer.py eval/standin/transcripts_<tag>.tsv
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1] / "standin"


def words(s):
    return re.sub(r"[^\w\s]", " ", (s or "").lower()).split()


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


hyp = dict(ln.rstrip("\n").split("\t", 1) for ln in open(sys.argv[1]) if "\t" in ln)
agg = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(EVAL / "manifest.csv")):
    ref, h = words(r["spoken"]), words(hyp.get(r["clip"], ""))
    for k in ("all", f"cond={r['cond']}", f"accent={r['accent']}"):
        agg[k][0] += edits(ref, h)
        agg[k][1] += len(ref)
for k in sorted(agg, key=lambda k: (k != "all", k)):
    e, n = agg[k]
    print(f"{k:16s} WER {100 * e / n:5.1f}%  ({e}/{n})")
