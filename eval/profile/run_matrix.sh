#!/usr/bin/env bash
# every memory/latency row of the T-238 report, plus giga_default_t4 (T-242); appends "label,phase,rss,hwm,swap,..." lines to $OUT
# usage: BUNDLE=... MODELS=... BUILD=... CLIPS=... OUT=results.txt run_matrix.sh   (see docker_run.sh for the env)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${OUT:?}"; : > "$OUT"
Z=/usr/share/mira/voice/zipformer/sherpa-onnx-zipformer-gigaspeech-2023-12-12
SHIPPED=/opt/mira/bin/sherpa_asr_server EXP=/opt/mira/exp/sherpa_asr_server_exp DEFAULT=/opt/mira/exp/sherpa_asr_server_default
G="$Z/encoder-epoch-30-avg-1.int8.onnx $Z/decoder-epoch-30-avg-1.int8.onnx $Z/joiner-epoch-30-avg-1.int8.onnx $Z/tokens.txt"
S="/models/zip-small/encoder-epoch-99-avg-1.int8.onnx /models/zip-small/decoder-epoch-99-avg-1.int8.onnx /models/zip-small/joiner-epoch-99-avg-1.int8.onnx /models/zip-small/tokens.txt"
M="/models/moonshine-tiny/encoder_model.ort /models/moonshine-tiny/decoder_model_merged.ort - /models/moonshine-tiny/tokens.txt"
ARENA_OFF='EnableCpuMemArena=0\n'
TUNE=(-e MIRA_ASR_MALLOC_TRIM=1 -e MIRA_ASR_MMAP_THRESHOLD=65536)
UNTUNED=(-e MIRA_ASR_MALLOC_TRIM=0 -e MIRA_ASR_MMAP_THRESHOLD=0)   # the exp build defaults to trim only, like production
MS=(-e MIRA_ASR_MODEL=moonshine_v2)
# row_ <label> <cpus> <ort.conf> [-e VAR=val ...] -- <server> <model files> <threads> <method>
row_() { local label=$1; shift; "$HERE/docker_run.sh" profile "$1" "$label" "${@:2}" >> "$OUT" || true; }

for t in 4 2 1; do
  row_ giga_shipped_t$t        $t "$ARENA_OFF" -- $SHIPPED $G $t greedy_search
  [ $t = 4 ] && row_ giga_default_t4 4 "$ARENA_OFF" -- $DEFAULT $G 4 greedy_search
  row_ giga_tuned_t$t          $t "$ARENA_OFF" "${TUNE[@]}" -- $EXP $G $t greedy_search
  row_ zipsmall_shipped_t$t    $t "$ARENA_OFF" "${UNTUNED[@]}" -- $EXP $S $t greedy_search
  row_ zipsmall_tuned_t$t      $t "$ARENA_OFF" "${TUNE[@]}" -- $EXP $S $t greedy_search
  row_ moonshine_shipped_t$t   $t "$ARENA_OFF" "${MS[@]}" "${UNTUNED[@]}" -- $EXP $M $t greedy_search
  row_ moonshine_tuned_t$t     $t "$ARENA_OFF" "${MS[@]}" "${TUNE[@]}" -- $EXP $M $t greedy_search
done
row_ giga_shipped_t4_arenaON            4 ""                                       -- $SHIPPED $G 4 greedy_search
row_ giga_shipped_t4_nomempattern       4 'EnableCpuMemArena=0\nEnableMemPattern=0\n' -- $SHIPPED $G 4 greedy_search
row_ giga_shipped_t4_beam4              4 "$ARENA_OFF" -- $SHIPPED $G 4 modified_beam_search
row_ giga_glibc_tunable_only_t4         4 "$ARENA_OFF" -e GLIBC_TUNABLES=glibc.malloc.mmap_threshold=65536 -- $SHIPPED $G 4 greedy_search
row_ giga_trim_only_t4                  4 "$ARENA_OFF" -e MIRA_ASR_MALLOC_TRIM=1 -e MIRA_ASR_MMAP_THRESHOLD=0 -- $EXP $G 4 greedy_search
row_ giga_tuned_t4_arenaON              4 "" "${TUNE[@]}" -- $EXP $G 4 greedy_search
