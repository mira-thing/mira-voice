// persistent on-device ASR sidecar

#include <errno.h>
#include <limits.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sherpa-onnx/c-api/c-api.h"

// disables ort's cpu arena, which otherwise keeps the longest clips activations (~80MB) forever
#define ORT_CONF "/usr/share/mira/voice/zipformer/ort.conf"

// keeps freed model-load blocks out of brk, where glibc would hold them resident: idle RSS 257 -> 142 MB (eval/profile/README.md)
#define ASR_MMAP_THRESHOLD 65536

#ifdef MIRA_ASR_EXP
// profiling-only env knobs, compiled in with -DMIRA_ASR_EXP (never the shipped build); see eval/profile/README.md
static long env_long(const char *name, long def) {
  const char *v = getenv(name);
  return (v != NULL && *v != '\0') ? atol(v) : def;
}

// mallopt takes an int: reject anything outside 0..INT_MAX (or non-numeric) and use the default
static long env_threshold(const char *name, long def) {
  const char *v = getenv(name);
  if (v == NULL || *v == '\0') return def;
  char *end;
  errno = 0;
  long n = strtol(v, &end, 10);
  if (errno != 0 || *end != '\0' || n < 0 || n > INT_MAX) {
    fprintf(stderr, "sherpa_asr_server: %s=%s out of range 0..%d, using %ld\n", name, v, INT_MAX, def);
    return def;
  }
  return n;
}
#endif

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr,
            "usage: %s <encoder> <decoder> <joiner> <tokens> [num_threads] [decoding_method]\n",
            argv[0]);
    return 2;
  }
  const char *encoder = argv[1];
  const char *decoder = argv[2];
  const char *joiner = argv[3];
  const char *tokens = argv[4];
  int num_threads = (argc > 5) ? atoi(argv[5]) : 4;
  const char *method = (argc > 6) ? argv[6] : "greedy_search";

  // line buffer stdout so each transcript flushes over the pipe
  setvbuf(stdout, NULL, _IOLBF, 0);

  SherpaOnnxOfflineRecognizerConfig config;
  memset(&config, 0, sizeof(config));
  config.feat_config.sample_rate = 16000;
  config.feat_config.feature_dim = 80;
#ifdef MIRA_ASR_EXP
  const char *model = getenv("MIRA_ASR_MODEL");
  if (model != NULL && strcmp(model, "moonshine_v2") == 0) {
    config.model_config.moonshine.encoder = encoder;
    config.model_config.moonshine.merged_decoder = decoder;
  } else
#endif
  {
    config.model_config.transducer.encoder = encoder;
    config.model_config.transducer.decoder = decoder;
    config.model_config.transducer.joiner = joiner;
  }
  config.model_config.tokens = tokens;
  config.model_config.num_threads = num_threads;

#ifdef MIRA_ASR_EXP
  const char *ort_conf = getenv("MIRA_ASR_ORT_CONF");
  if (ort_conf == NULL || *ort_conf == '\0') ort_conf = ORT_CONF;
  char provider[512];
  snprintf(provider, sizeof(provider), "cpu:%s", ort_conf);
  config.model_config.provider = access(ort_conf, R_OK) == 0 ? provider : "cpu";
#else
  config.model_config.provider = access(ORT_CONF, R_OK) == 0 ? "cpu:" ORT_CONF : "cpu";
#endif

  long mmap_threshold = ASR_MMAP_THRESHOLD;
  int trim = 1;
#ifdef MIRA_ASR_EXP
  mmap_threshold = env_threshold("MIRA_ASR_MMAP_THRESHOLD", ASR_MMAP_THRESHOLD);
  trim = env_long("MIRA_ASR_MALLOC_TRIM", 1) != 0;
#endif
  if (mmap_threshold > 0 && mallopt(M_MMAP_THRESHOLD, (int)mmap_threshold) == 0)
    fprintf(stderr, "sherpa_asr_server: mallopt(M_MMAP_THRESHOLD) failed, continuing\n");
  config.model_config.debug = 0;
  config.decoding_method = method;
  config.max_active_paths = 4;

  fprintf(stderr, "sherpa_asr_server: loading %s (threads=%d, method=%s, provider=%s", encoder, num_threads,
          method, config.model_config.provider);
#ifdef MIRA_ASR_EXP
  fprintf(stderr, ", trim=%d mmap_threshold=%ld", trim, mmap_threshold);
#endif
  fprintf(stderr, ")...\n");
  const SherpaOnnxOfflineRecognizer *rec = SherpaOnnxCreateOfflineRecognizer(&config);
  if (rec == NULL) {
    fprintf(stderr, "sherpa_asr_server: failed to create recognizer\n");
    return 3;
  }
  if (trim) malloc_trim(0);
  fprintf(stderr, "sherpa_asr_server: model loaded, ready\n");
  printf("READY\n");
  fflush(stdout);

  char line[8192];
  while (fgets(line, sizeof(line), stdin) != NULL) {
    size_t n = strlen(line);
    while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
    if (n == 0) {
      printf("\n");
      fflush(stdout);
      continue;
    }

    const SherpaOnnxWave *wave = SherpaOnnxReadWave(line);
    if (wave == NULL) {
      fprintf(stderr, "sherpa_asr_server: read wave failed: %s\n", line);
      printf("\n");
      fflush(stdout);
      continue;
    }

    const SherpaOnnxOfflineStream *stream = SherpaOnnxCreateOfflineStream(rec);
    SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                    wave->num_samples);
    SherpaOnnxDecodeOfflineStream(rec, stream);
    const SherpaOnnxOfflineRecognizerResult *res = SherpaOnnxGetOfflineStreamResult(stream);

    const char *text = (res != NULL && res->text != NULL) ? res->text : "";
    for (const char *p = text; *p != '\0'; ++p) putchar(*p == '\n' ? ' ' : *p);
    putchar('\n');
    fflush(stdout);

    SherpaOnnxDestroyOfflineRecognizerResult(res);
    SherpaOnnxDestroyOfflineStream(stream);
    SherpaOnnxFreeWave(wave);
    if (trim) malloc_trim(0);
  }

  SherpaOnnxDestroyOfflineRecognizer(rec);
  return 0;
}
