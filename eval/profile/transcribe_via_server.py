#!/usr/bin/env python3
# transcribe every eval clip through the real sherpa_asr_server (same decode path as the device)
# usage: transcribe_via_server.py <tag> <server argv...>   -> eval/standin/transcripts_<tag>.tsv (refuses to overwrite), same format
#        as host_transcribe_zipformer.py; reads eval/standin/clips/ only
import glob
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from standin import ROOT, create  # noqa: E402

EVAL = str(ROOT)
tag, argv = sys.argv[1], sys.argv[2:]
p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
assert p.stdout.readline().strip() == "READY"
clips = sorted(glob.glob(f"{EVAL}/clips/**/*.wav", recursive=True))
t0 = time.time()
with create(f"{EVAL}/transcripts_{tag}.tsv") as out:
    for c in clips:
        p.stdin.write(c + "\n")
        p.stdin.flush()
        out.write(f"{os.path.relpath(c, EVAL)}\t{p.stdout.readline().strip()}\n")
print(f"{tag}: {len(clips)} clips in {time.time() - t0:.1f}s -> transcripts_{tag}.tsv")
p.stdin.close()
p.wait()
