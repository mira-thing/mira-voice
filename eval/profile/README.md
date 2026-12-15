# ASR sidecar memory profile and model comparison (T-238)

Everything ran in `linux/arm64` Docker on an Apple-silicon Mac with the bundle's own glibc 2.41 loader, the same
aarch64 `libonnxruntime.so` (1.24.4) and `libsherpa-onnx-c-api.so` the device runs. Nothing touched a device.
Times are Apple-silicon timings (`--cpus=N`), not Cortex-A53: use them to compare rows, not as device latency.

## Results (4 threads, `greedy_search`, ort.conf `EnableCpuMemArena=0` as shipped)

| config | idle MB | load peak MB | peak MB, 4.5 s clip | peak MB, 10.7 s clip | load s | transcribe s (4.5 / 10.7 s clip) | local-accept (all / excl. latam) | WER |
|---|---|---|---|---|---|---|---|---|
| gigaspeech zipformer int8 (shipped binary) | 257 | 259 | 270 | 328 | 1.0 | 0.06 / 0.10 | 40% / 48% | 63.8% |
| same + `MIRA_ASR_MALLOC_TRIM=1 MIRA_ASR_MMAP_THRESHOLD=65536` (T-238, exp build, not shipped) | **142** | 235 | 177 | 213 | 1.0 | 0.07 / 0.13 (~30% slower on the long clip) | same (decode path unchanged) | same |
| zipformer-small-en (LibriSpeech, enc int8 26 MB) | 129 | 131 | 148 | 184 | 0.5 | 0.05 / 0.08 | 19% / 23% | 83.6% |
| same + trim + mmap threshold | **83** | 124 | 110 | 139 | 0.5 | 0.05 / 0.09 | same | same |
| moonshine-tiny-en v2 quantized (.ort, enc 13 MB + dec 30 MB) | 122 | 150 | 123 | 151 (clip fails, see below) | 0.25 | 0.06 / 0.05 (empty result) | 28% / 33% | 83.3% |
| same + trim + mmap threshold | **84** | 131 | 91 | 106 (clip fails) | 0.27 | 0.07 / 0.07 (empty result) | same | same |

The "+ trim + mmap threshold" rows above are T-238 exp-build measurements with the threshold; the shipped sidecar runs trim only
(next section), and the small-model and moonshine rows were not re-measured without the threshold.

### Default since T-242

`malloc_trim(0)` after model load and after each decoded transcript is compiled into `sherpa_asr_server`. It reads no
environment variables, so the shipped sidecar behaves the same whatever starts it. There is no `mallopt(M_MMAP_THRESHOLD)`:
with it the 10.7 s clip peaks 26 MB lower (213 vs 239 MB) but transcribes ~30% slower (0.13 s vs 0.10 s), because every
activation over 64 KiB becomes a fresh `mmap` and zero-fill on each decode, which would cost more on a Cortex-A53. Trim alone
gives the whole idle drop. The `MIRA_ASR_*` knobs exist only in the experiment build (`-DMIRA_ASR_EXP`, set by
`build_exp_server.sh` alone), which also writes `trim=` and `mmap_threshold=` on its stderr "loading" line:

- `sherpa_asr_server_default`: the production configuration, no `-D`.
- `sherpa_asr_server_exp`: with no env it equals the default (trim, no threshold). For an untuned row pass
  `-e MIRA_ASR_MALLOC_TRIM=0`; for the threshold row add `-e MIRA_ASR_MMAP_THRESHOLD=65536` (`UNTUNED`/`TUNE` in `run_matrix.sh`);
  `0` or unset for the threshold means no `mallopt`. Moonshine needs the exp build with `-e MIRA_ASR_MODEL=moonshine_v2`.

| config | idle MB | load peak MB | peak MB, 4.5 s clip | peak MB, 10.7 s clip | load s | transcribe s (4.5 / 10.7 s clip) |
|---|---|---|---|---|---|---|
| `giga_shipped_t4`: bundle `bin/sherpa_asr_server` (untrimmed) | 258 | 260 | 271 | 328 | 0.95 | 0.06 / 0.11 |
| `giga_default_t4`: `sherpa_asr_server_default` (trim only) | **144** | 260 | 192 | 238 | 0.91 | 0.07 / 0.11 |
| `giga_tuned_t4` (opt-in, exp build: trim + `MIRA_ASR_MMAP_THRESHOLD=65536`) | 143 | 235 | 177 | 213 | 0.96 | 0.07 / 0.13 |

Transcripts of both clips, first and repeat pass, are byte-identical between the shipped and default binaries. Same
container, 4 cpus, `EnableCpuMemArena=0`; two runs of each row, values are the mean (idle and peak within 3 MB, transcribe
within 0.01 s; the threshold row's 0.13 s on the long clip held in both). Trim costs no decode time (long-clip transcribe
matches the shipped build); the threshold buys 25 MB of peak at ~30% decode time.
Peaks after a repeat pass were 184 / 234 MB (default) and 299 / 336 MB (shipped).

"Idle" is VmRSS two seconds after READY. "Peak" is VmHWM reset (`/proc/PID/clear_refs`=5) just before the transcribe.
Swap was 0 everywhere. Raw rows, all thread counts: `run_matrix.sh` output.

Other giga rows (4 threads): arena ON 259 idle, and 370 after four transcribes (the ort.conf already disables it, so
this is what the shipped file saves); `EnableMemPattern=0` 257 (no effect); `modified_beam_search` 259 (no effect);
`GLIBC_TUNABLES=glibc.malloc.mmap_threshold=65536` on the unmodified binary 170 idle / 235 peak 10.7 s;
trim only 144 idle / 259 load peak / 239 peak 10.7 s (this is now the default build); trim + mmap threshold + arena ON 143 idle, then 274 after four transcribes.

Threads 1/2/4: idle and peak differ by under 3 MB on every model. Giga transcribe of the 10.7 s clip is 0.20 / 0.13 / 0.10 s
at 1 / 2 / 4 threads. num_threads is not a memory lever.

## Where the memory goes

1. Idle RSS of the shipped giga build is 257 MB, all but ~15 MB of libs in one `[heap]` (brk) mapping (`smaps_summary.sh`).
   About 115 MB of it is freed load-time memory (protobuf parse buffer, the 70 MB file read) that glibc keeps resident:
   inferred, not traced: glibc's dynamic mmap threshold rises past a freed block, so later big allocations land in brk.
   `malloc_trim(0)` after load, or a fixed `M_MMAP_THRESHOLD`, returns it. 257 -> 144 MB idle, no model change; the shipped
   sidecar uses trim only (the threshold is slower, see "Default since T-242").
2. The ~126 MB left is live anonymous memory plus ~16 MB of mapped library pages. A pip-ORT experiment on the encoder alone
   (`ort_session_mem.py`, onnxruntime 1.32 in Python, so indicative only; interpreter + ORT baseline of 22 MB anon removed):
   session from bytes ~173 MB anon after trim, from a path ~105 MB, weights as external data (ORT mmaps them) ~102 MB,
   external data + `session.disable_prepacking=1` ~41 MB anon, with the weights as clean file-backed pages. So ORT holds
   roughly weights x1 for the tensors plus a prepacked copy; the prepacked copy is the largest removable part.
   Untested: inference speed without prepacking, and whether it works through sherpa (see below).
3. Activations scale with clip length: with the trimmed idle of ~143 MB, peak is +35 MB for 4.5 s and +71 MB for 10.7 s
   (giga), independent of thread count. With the arena off they are freed after each transcribe, but without trim ~12 MB stays resident in the heap.
4. Weights copy vs per-thread buffers: per-thread cost is not measurable (threads 1/2/4 identical).

## Moonshine tiny limitation

With sherpa-onnx 1.13.3 + ORT 1.24.4, a 10.7 s clip returns an empty result (ORT broadcast error in the decoder
cross-attention, "2 by 442"); a clip truncated to 9 s decodes, a 10.0 s truncation does not. The daemon's default command
cap is 5.1 s (`oww_wake --cmd-secs`), so this only matters if the cap is raised. Cause not investigated.

## Accuracy, and what was changed in the harness

`gen_eval.py` and `score_eval.py` run with their logic unchanged; they only take an `EVAL_DATA_ROOT` env (default: `eval/`) that
moves the index, manifest, clips and raw TTS elsewhere. The real catalog (`eval/index/`, gitignored) and a CUDA box for
Parler-TTS were not available, so everything the harness generates lives under `eval/standin/` (gitignored) and **never**
under the real `eval/index/`, `eval/clips/`, `eval/manifest.csv` or `eval/transcripts_*.tsv`, which hold personal data.
The stand-in writers (`build_standin_index.py`, `mic_sim_clips.py`, `transcribe_via_server.py`, `gen_eval.py` with
`EVAL_DATA_ROOT` set) create files exclusively and fail rather than overwrite; delete `eval/standin/` to start over.
- `build_standin_index.py` builds `eval/standin/index/phonetic_index_device.json` from the public HF `maharshipandya/spotify-tracks-dataset`
  (3000 tracks, English-leaning genres, still many Hindi/Spanish titles).
- `EVAL_DATA_ROOT=eval/standin gen_eval.py 1.0 --plan-only` writes the unchanged 596-clip manifest; `gen_audio_say.py` replaces the Parler stage with
  macOS `say` voices (no en-IN/en-AU male voices, so in/au genders are approximate; **latam is Spanish voices reading English,
  not an accent proxy**, hence the "excl. latam" column); `mic_sim_clips.py` is gen_eval's mic-sim half, unchanged logic.
- `host_transcribe_zipformer.py` is transducer-only and defaults to `modified_beam_search` (the device runs greedy), so
  `transcribe_via_server.py` drives the real `sherpa_asr_server` instead, same TSV format.
- `wer.py` adds WER against the manifest's spoken text (reference includes obscure names, so absolute WER is high).
Absolute numbers are not comparable to the real corpus; the ranking is the signal. Scores via `score_eval.py` (local-accept /
right-item-found any tier / raw name survival): giga 40% / 48% / 21%, zipformer-small 19% / 32% / 16%, moonshine 28% / 39% / 18%
(all 596 clips). Excl. latam (478 clips), giga / zipformer-small / moonshine: local-accept 48% / 23% / 33%, found 58% / 38% / 48%.

## Reproduce

```sh
S=~/asr-t238; mkdir -p $S                      # keep large files out of git
# 1. bundle (fetch-artifacts.sh needs huggingface-cli or git-lfs; this is the same files by curl, md5 matches MANIFEST.txt)
BASE=https://huggingface.co/mira-thing/mira-voice/resolve/main
curl -fsS "https://huggingface.co/api/models/mira-thing/mira-voice/tree/main?recursive=true" | python3 -I -c "
import json,sys
for f in json.load(sys.stdin):
  p=f['path']
  if f.get('size') and (p.startswith(('lib/','zipformer/')) or p=='bin/sherpa_asr_server'): print(p)" > $S/list.txt
while read p; do mkdir -p $S/bundle/$(dirname $p); curl -fsSL -o $S/bundle/$p $BASE/$p; done < $S/list.txt
chmod +x $S/bundle/bin/* $S/bundle/lib/ld-linux-aarch64.so.1
# 2. candidates
R=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models; mkdir -p $S/models
for m in sherpa-onnx-zipformer-small-en-2023-06-26:zip-small sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27:moonshine-tiny; do
  mkdir -p $S/models/x && curl -fsSL $R/${m%%:*}.tar.bz2 | tar -xj -C $S/models/x && mv $S/models/x/${m%%:*} $S/models/${m##*:}; done
# 3. server builds (sherpa_asr_server_default, and sherpa_asr_server_exp with the MIRA_ASR_* env knobs), and the profiling clips
eval/profile/build_exp_server.sh $S/bundle $S/build; eval/profile/gen_profile_clips.sh $S/clips
# 4. memory/latency rows
BUNDLE=$S/bundle MODELS=$S/models BUILD=$S/build CLIPS=$S/clips OUT=$S/results.txt eval/profile/run_matrix.sh
#    breakdown: SMAPS=1 eval/profile/docker_run.sh profile 4 x 'EnableCpuMemArena=0\n' -- <server argv>  (env as run_matrix.sh)
docker build -q --platform linux/arm64 -t mira-asr-eval -f eval/profile/Dockerfile.eval eval/profile
docker run --rm --platform linux/arm64 -v $PWD/eval/profile:/prof:ro -v $S/bundle/zipformer:/z:ro -v $S/ext:/ext mira-asr-eval \
  python /prof/ort_session_mem.py /z/sherpa-onnx-zipformer-gigaspeech-2023-12-12/encoder-epoch-30-avg-1.int8.onnx /ext
# 5. accuracy
curl -fsSL -o $S/dataset.csv https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv
#    everything lands in eval/standin/ (gitignored); the real eval/index, eval/clips, eval/manifest.csv are never written.
#    Writers refuse to overwrite: remove eval/standin/ to redo a step.
export EVAL_DATA_ROOT=$PWD/eval/standin
python3 -I eval/profile/build_standin_index.py $S/dataset.csv 3000 && python3 -I eval/gen_eval.py 1.0 --plan-only
python3 -I eval/profile/gen_audio_say.py     # macOS
docker run --rm --platform linux/arm64 -v $PWD/eval:/eval mira-asr-eval python /eval/profile/mic_sim_clips.py
export BUNDLE=$S/bundle MODELS=$S/models BUILD=$S/build; Z=/usr/share/mira/voice/zipformer/sherpa-onnx-zipformer-gigaspeech-2023-12-12
eval/profile/docker_run.sh transcribe giga_greedy -- /opt/mira/bin/sherpa_asr_server $Z/encoder-epoch-30-avg-1.int8.onnx \
  $Z/decoder-epoch-30-avg-1.int8.onnx $Z/joiner-epoch-30-avg-1.int8.onnx $Z/tokens.txt 4 greedy_search
eval/profile/docker_run.sh transcribe zipsmall_greedy -e MIRA_ASR_MALLOC_TRIM=0 -- /opt/mira/exp/sherpa_asr_server_exp /models/zip-small/encoder-epoch-99-avg-1.int8.onnx \
  /models/zip-small/decoder-epoch-99-avg-1.int8.onnx /models/zip-small/joiner-epoch-99-avg-1.int8.onnx /models/zip-small/tokens.txt 4 greedy_search
eval/profile/docker_run.sh transcribe moonshine -e MIRA_ASR_MODEL=moonshine_v2 -e MIRA_ASR_MALLOC_TRIM=0 -- /opt/mira/exp/sherpa_asr_server_exp \
  /models/moonshine-tiny/encoder_model.ort /models/moonshine-tiny/decoder_model_merged.ort - /models/moonshine-tiny/tokens.txt 4 greedy_search
docker run --rm --platform linux/arm64 -v $PWD/eval:/eval -e EVAL_DATA_ROOT=/eval/standin mira-asr-eval \
  python /eval/score_eval.py /eval/standin/transcripts_<tag>.tsv   # ~3 min
python3 -I eval/profile/wer.py eval/standin/transcripts_<tag>.tsv
```

## Daemon impact (`mira-daemon/daemon/voice_sherpa.go`)

- Trim: none, compiled into `sherpa_asr_server` (T-242); the sidecar needs rebuilding and re-uploading to the bundle.
- zipformer-small: none. The daemon globs `encoder*int8.onnx`, `decoder*int8.onnx`, `joiner*int8.onnx`, `tokens.txt` in the
  model dir, and the small model uses those names; only the model dir and the HF bundle change.
- Moonshine: yes. Different files (`encoder_model.ort`, `decoder_model_merged.ort`, no joiner), different argv, and
  a moonshine-capable sidecar (only the `-DMIRA_ASR_EXP` build selects it, via `MIRA_ASR_MODEL=moonshine_v2`; production
  has no such switch, so this needs a new flag or argv), plus a decision on clips over ~9 s.
- ONNX weight mmap / no prepack: needs a patched sherpa-onnx (it loads from bytes and exposes no session config entries
  beyond ort.conf's `EnableCpuMemArena` / `EnableMemPattern`); a build-pipeline change, not a daemon change.
