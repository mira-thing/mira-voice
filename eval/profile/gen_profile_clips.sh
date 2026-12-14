#!/usr/bin/env bash
# the two clips profile_asr_mem.sh times (clip_a ~4.5s, clip_b ~10.7s), macOS voices -> 16k mono wav
# usage: gen_profile_clips.sh <out dir>
set -euo pipefail
out=$1; mkdir -p "$out"
say -v Samantha -o "$out/a.aiff" "Hey mira, play the album Dark Side of the Moon by Pink Floyd on shuffle please"
say -v Samantha -o "$out/b.aiff" "Hey mira, play the album Dark Side of the Moon by Pink Floyd on shuffle please, and then after that song finishes, queue up something by Fleetwood Mac, and turn the volume down a little bit"
for x in a b; do afconvert -f WAVE -d LEI16@16000 -c 1 "$out/$x.aiff" "$out/clip_$x.wav"; done
