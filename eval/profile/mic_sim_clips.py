#!/usr/bin/env python3
# apply device_mic_sim to eval/standin/raw_tts/ -> eval/standin/clips/ (the post-TTS half of gen_eval.py's loop, unchanged)
# refuses to overwrite; never touches the real eval/clips/
import csv
import sys
from pathlib import Path

import soundfile as sf

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from device_mic_sim import SR, apply_device_mic, load_clean  # noqa: E402
from standin import ROOT, create  # noqa: E402

rows = list(csv.DictReader(open(ROOT / "manifest.csv")))
clips = [ROOT / r["clip"] for r in rows]
existing = [c for c in clips if c.exists()]
if existing:
    sys.exit(f"refusing to overwrite {len(existing)} existing clips, e.g. {existing[0]}")
for i, (r, clip) in enumerate(zip(rows, clips)):
    raw = ROOT / "raw_tts" / r["accent"] / r["cond"] / f"{int(r['idx']):03d}.wav"
    y = apply_device_mic(load_clean(str(raw)), profile=r["cond"], seed=1000 + i)
    with create(clip, "xb") as f:
        sf.write(f, y, SR, format="WAV", subtype="PCM_16")
print("mic-sim done")
