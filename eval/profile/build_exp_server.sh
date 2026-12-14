#!/usr/bin/env bash
# build src/sherpa_asr_server.c against the bundle's libsherpa-onnx-c-api.so as sherpa_asr_server_default (production, no -D)
# and sherpa_asr_server_exp (-DMIRA_ASR_EXP: MIRA_ASR_* env knobs); the only place MIRA_ASR_EXP is defined
# usage: build_exp_server.sh <bundle dir> <out dir>      header = upstream sherpa-onnx v1.13.3 c-api.h (the bundled lib's API)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
bundle=$1 out=$2; mkdir -p "$out" "$out/inc/sherpa-onnx/c-api"
curl -fsSL https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v1.13.3/sherpa-onnx/c-api/c-api.h -o "$out/inc/sherpa-onnx/c-api/c-api.h"
docker build -q --platform linux/arm64 -t mira-asr-prof -f "$HERE/Dockerfile.build" "$HERE" >/dev/null
docker run --rm --platform linux/arm64 -v "$ROOT/src:/src:ro" -v "$bundle/lib:/lib2:ro" -v "$out:/out" mira-asr-prof \
  bash -c 'set -e; for v in default exp; do
    d=; [ $v = exp ] && d=-DMIRA_ASR_EXP
    gcc -O2 -Wall -Wextra -Werror $d -I/out/inc -o /out/sherpa_asr_server_$v /src/sherpa_asr_server.c \
        -L/lib2 -l:libsherpa-onnx-c-api.so -Wl,-rpath,/opt/mira/lib
  done'
