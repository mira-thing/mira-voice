#!/usr/bin/env python3
# apply device_mic_sim to eval/raw_tts/ -> eval/clips/ (the post-TTS half of gen_eval.py's loop, unchanged)
import csv
import sys
from pathlib import Path

import soundfile as sf

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
from device_mic_sim import SR, apply_device_mic, load_clean  # noqa: E402

for i, r in enumerate(csv.DictReader(open(EVAL / "manifest.csv"))):
    raw = EVAL / "raw_tts" / r["accent"] / r["cond"] / f"{int(r['idx']):03d}.wav"
    clip = EVAL / r["clip"]
    clip.parent.mkdir(parents=True, exist_ok=True)
    y = apply_device_mic(load_clean(str(raw)), profile=r["cond"], seed=1000 + i)
    sf.write(clip, y, SR, subtype="PCM_16")
print("mic-sim done")
