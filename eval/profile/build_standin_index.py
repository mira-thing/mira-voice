#!/usr/bin/env python3
# build a stand-in phonetic_index_device.json under eval/standin/index/ from the public HF spotify-tracks dataset
# refuses to overwrite; never touches the real eval/index/
# usage: build_standin_index.py <dataset.csv> [n_tracks=3000]
import csv
import json
import random
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from standin import ROOT, create  # noqa: E402

src = sys.argv[1]
n_tracks = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
rng = random.Random(20260621)

# english-dominant genres only: the macOS en_* voices used for TTS mangle Spanish/Portuguese/Hindi titles
GENRES = {"pop", "rock", "hip-hop", "country", "r-n-b", "indie", "indie-pop", "alt-rock", "alternative", "dance", "electronic",
          "soul", "blues", "jazz", "folk", "metal", "punk", "punk-rock", "singer-songwriter", "funk", "disco", "rock-n-roll",
          "pop-film", "power-pop", "hard-rock", "grunge", "gospel", "acoustic", "house", "edm", "synth-pop", "emo", "goth",
          "new-age", "ska", "psych-rock", "hip-hop", "classical", "piano", "chill", "party", "songwriter", "show-tunes"}
rows = [r for r in csv.DictReader(open(src, newline="", encoding="utf-8"))
        if int(r["popularity"]) >= 35 and r["track_genre"] in GENRES]
rng.shuffle(rows)

tracks, artists, albums, seen_t = [], {}, {}, set()
for r in rows:
    if len(tracks) >= n_tracks:
        break
    artist = r["artists"].split(";")[0].strip()
    key = (r["track_name"].lower(), artist.lower())
    if key in seen_t:
        continue
    seen_t.add(key)
    uri = f"spotify:track:{r['track_id']}"
    tracks.append({"name": r["track_name"], "artist": artist, "uri": uri})
    artists.setdefault(artist, f"spotify:artist:{zlib.crc32(artist.encode()):010d}")
    albums.setdefault((r["album_name"], artist), f"spotify:album:{zlib.crc32((r["album_name"] + "|" + artist).encode()):010d}")

genres = sorted({r["track_genre"].replace("-", " ") for r in rows})
idx = {
    "tracks": tracks,
    "artists": [{"name": a, "uri": u} for a, u in artists.items()],
    "albums": [{"name": n, "artist": a, "uri": u} for (n, a), u in albums.items()],
    "playlists": [{"name": g, "uri": f"spotify:playlist:{i:06d}"} for i, g in enumerate(genres)],
}
out = ROOT / "index" / "phonetic_index_device.json"
with create(out) as f:
    json.dump({"index": idx}, f)
print(f"{out}: {len(idx['tracks'])} tracks, {len(idx['artists'])} artists, {len(idx['albums'])} albums, {len(idx['playlists'])} playlists")
