#!/usr/bin/env bash
# run the ASR sidecar profiler or the clip transcriber in a linux/arm64 container, via the bundle's own loader
# usage: BUNDLE=<fetched bundle dir> MODELS=<candidate models dir> BUILD=<dir with sherpa_asr_server_{default,exp}> \
#        docker_run.sh profile <cpus> <label> <ort.conf text> [-e VAR=val ...] -- <server argv...>
#        docker_run.sh transcribe <tag> [-e VAR=val ...] -- <server argv...>
# BUNDLE needs bin/ lib/ zipformer/ (fetch-artifacts.sh output, or the HF files by curl); server paths use the in-container
# layout: /opt/mira/{bin,lib,exp}, /usr/share/mira/voice/zipformer, /models, /clips.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EVAL="$(dirname "$HERE")"
: "${BUNDLE:?}" "${MODELS:?}" "${BUILD:?}"
mode=$1; shift
common=(--rm --platform linux/arm64 -v "$BUNDLE/bin:/opt/mira/bin:ro" -v "$BUNDLE/lib:/opt/mira/lib:ro"
        -v "$BUNDLE/zipformer:/usr/share/mira/voice/zipformer:ro" -v "$MODELS:/models:ro" -v "$BUILD:/opt/mira/exp:ro")
LOADER=(/opt/mira/lib/ld-linux-aarch64.so.1 --library-path /opt/mira/lib)
case $mode in
  profile)
    cpus=$1 label=$2 conf=$3; shift 3
    envs=(); while [ "$1" = -e ]; do envs+=(-e "$2"); shift 2; done; shift   # drop --
    f=$(mktemp); trap 'rm -f "$f"' EXIT; printf "%b" "$conf" >"$f"
    docker run "${common[@]}" ${envs[@]+"${envs[@]}"} -e SMAPS -e TOP --cpus="$cpus" -v "$f:/usr/share/mira/voice/zipformer/ort.conf:ro" \
      -v "${CLIPS:?}:/clips:ro" -v "$HERE:/prof:ro" debian:stable-slim \
      bash /prof/profile_asr_mem.sh "$label" /clips/clip_a.wav /clips/clip_b.wav -- "${LOADER[@]}" "$@" 2>/dev/null
    ;;
  transcribe)
    tag=$1; shift
    envs=(); while [ "$1" = -e ]; do envs+=(-e "$2"); shift 2; done; shift
    docker run "${common[@]}" ${envs[@]+"${envs[@]}"} -v "$EVAL:/eval" mira-asr-eval \
      python /eval/profile/transcribe_via_server.py "$tag" "${LOADER[@]}" "$@" 2>/dev/null
    ;;
esac
