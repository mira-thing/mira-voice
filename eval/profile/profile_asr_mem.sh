#!/usr/bin/env bash
# profile sherpa_asr_server memory + latency: idle/peak VmRSS, VmHWM, VmSwap, load s, per-clip transcribe s
# usage: profile_asr_mem.sh <label> <clip.wav>... -- <server argv...>   (run inside the linux/arm64 container)
set -euo pipefail
label="$1"; shift
clips=()
while [ "$1" != "--" ]; do clips+=("$1"); shift; done
shift
fifo_in=$(mktemp -u); fifo_out=$(mktemp -u); mkfifo "$fifo_in" "$fifo_out"
now() { date +%s.%N; }
kb() { awk -v k="$2" '$1==k":"{print $2}' "/proc/$1/status"; }
row() { echo "$label,$1,rss_mb=$(awk "BEGIN{printf \"%.1f\", $(kb "$pid" VmRSS)/1024}"),hwm_mb=$(awk "BEGIN{printf \"%.1f\", $(kb "$pid" VmHWM)/1024}"),swap_mb=$(awk "BEGIN{printf \"%.1f\", $(kb "$pid" VmSwap)/1024}")$2"; }

t0=$(now)
"$@" <"$fifo_in" >"$fifo_out" 2>&2 &
pid=$!
exec 3>"$fifo_in" 4<"$fifo_out"
read -r first <&4
[ "$first" = READY ] || { echo "no READY: $first" >&2; exit 1; }
t1=$(now)
load=$(awk "BEGIN{printf \"%.2f\", $t1-$t0}")
sleep 2
row idle ",load_s=$load"
[ -z "${SMAPS:-}" ] || "$(dirname "$0")/smaps_summary.sh" "$pid"
for c in "${clips[@]}"; do
  echo 5 >"/proc/$pid/clear_refs"   # reset VmHWM so it reports this transcribe's peak, not the load peak
  s=$(now); echo "$c" >&3; read -r txt <&4; e=$(now); sleep 0.5   # let any post-transcript malloc_trim finish before sampling
  row "after:$(basename "$c")" ",transcribe_s=$(awk "BEGIN{printf \"%.2f\", $e-$s}"),text=\"$txt\""
done
# second pass: repeat to see growth / steady-state
for c in "${clips[@]}"; do
  echo 5 >"/proc/$pid/clear_refs"
  s=$(now); echo "$c" >&3; read -r txt <&4; e=$(now); sleep 0.5   # let any post-transcript malloc_trim finish before sampling
  row "repeat:$(basename "$c")" ",transcribe_s=$(awk "BEGIN{printf \"%.2f\", $e-$s}"),text=\"$txt\""
done
exec 3>&-
wait "$pid" 2>/dev/null || true
rm -f "$fifo_in" "$fifo_out"
