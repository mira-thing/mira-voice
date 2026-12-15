#!/usr/bin/env python3
# macOS stand-in for gen_eval.py's Parler-TTS stage: say -> 16k wav at eval/standin/raw_tts/ (existing files are skipped, never overwritten)
# usage: gen_audio_say.py   (after `EVAL_DATA_ROOT=eval/standin gen_eval.py <scale> --plan-only`)
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from standin import ROOT  # noqa: E402

EVAL = ROOT
VOICES = {  # (accent, gender) -> macOS voice; no en_IN/en_AU female or latam-accented English voice exists
    ("us", "man"): "Fred", ("us", "woman"): "Samantha",
    ("gb", "man"): "Daniel", ("gb", "woman"): "Flo (English (UK))",
    ("in", "man"): "Aman", ("in", "woman"): "Rishi",
    ("au", "man"): "Karen", ("au", "woman"): "Karen",
    ("latam", "man"): "Reed (Spanish (Mexico))", ("latam", "woman"): "Paulina",
}
RATE = {0.7: 160, 1.0: 180, 1.3: 210}

rows = list(csv.DictReader(open(EVAL / "manifest.csv")))
done = 0
with tempfile.TemporaryDirectory() as td:
    for r in rows:
        raw = EVAL / "raw_tts" / r["accent"] / r["cond"] / f"{int(r['idx']):03d}.wav"
        if raw.exists():
            continue
        raw.parent.mkdir(parents=True, exist_ok=True)
        gender = r["tts_voice"].split("_")[1]
        aiff = Path(td) / "t.aiff"
        subprocess.run(["say", "-v", VOICES[(r["accent"], gender)], "-r", str(RATE[float(r["tts_temp"])]),
                        "-o", str(aiff), "--", r["spoken"]], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(raw)], check=True)
        done += 1
print(f"synthesized {done} new clips under {EVAL}/raw_tts/")
