// 实验 A 第二步：3 个维度固件 + TTL/USB 指令选择条件。
// 不修改现有的 spike_kernel_energy.ino / 37 个构建。
// 编译宏只固定 N_IN/N_OUT；T、发放率/事件数、存储、内核全部运行时选择。
// 串口指令：RUN,<IDXPLUS|DENSE|ANN|NOP|IDLE>,<T>,<rate_permille>,<SRAM|PSRAM>,<events>
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_cpu.h>
#include <esp_memory_utils.h>
#include <esp_psram.h>
#include <math.h>

#ifndef CFG_N_IN
#define CFG_N_IN 128
#endif
#ifndef CFG_N_OUT
#define CFG_N_OUT 128
#endif
#define N_IN CFG_N_IN
#define N_OUT CFG_N_OUT
#define MAX_T 4
#define K_ANN 0
#define K_DENSE 1
#define K_SKIP 2
#define K_IDX 3
#define K_IDXPLUS 4
#define IDLE 5
#define K_NOP 6

static uint32_t g_rng = 0x12345678u;
static volatile float g_sink = 0.0f;

static inline uint32_t xorshift32() {
  uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_rng = x; return x;
}
static inline float randf() { return (float)((int32_t)xorshift32()) / 2147483648.0f; }
static void fill_weights(float *w, size_t n) { for (size_t i = 0; i < n; ++i) w[i] = randf(); }

static int make_spikes(float *s, int T, float rate, int n, int exact_events) {
  int total = exact_events > 0 ? exact_events : (int)lroundf(rate * (float)n * (float)T);
  if (total > n * T) total = n * T;
  for (int i = 0; i < T * n; ++i) s[i] = 0.0f;
  if (total <= 0) return 0;
  int placed = 0, guard = 0;
  while (placed < total && guard++ < total * 100 + 1000) {
    int pos = (int)(xorshift32() % (uint32_t)(T * n));
    if (s[pos] == 0.0f) { s[pos] = 1.0f; ++placed; }
  }
  return total;
}

static int build_index(const float *s, uint16_t *idx, int n) {
  int c = 0; for (int j = 0; j < n; ++j) if (s[j] != 0.0f) idx[c++] = (uint16_t)j; return c;
}

// ---- 内核循环体与现有固件相同，仅使用 N_IN/N_OUT ----
__attribute__((noinline)) static void k_ann(const float *w, const float *x, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) for (int i = 0; i < N_OUT; ++i) {
    float a = acc[i];
    for (int j = 0; j < N_IN; ++j) a += w[i * N_IN + j] * x[t * N_IN + j];
    acc[i] = a;
  }
}
__attribute__((noinline)) static void k_dense(const float *w, const float *s, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) for (int j = 0; j < N_IN; ++j) {
    float sv = s[t * N_IN + j];
    for (int i = 0; i < N_OUT; ++i) acc[i] += w[j * N_OUT + i] * sv;
  }
}
__attribute__((noinline)) static void k_skip(const float *w, const float *s, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) for (int j = 0; j < N_IN; ++j) {
    if (s[t * N_IN + j] == 0.0f) continue;
    for (int i = 0; i < N_OUT; ++i) acc[i] += w[j * N_OUT + i];
  }
}
__attribute__((noinline)) static void k_idx(const float *w, const uint16_t *idx, const int *cnt, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) for (int k = 0; k < cnt[t]; ++k) {
    int j = idx[t * N_IN + k];
    for (int i = 0; i < N_OUT; ++i) acc[i] += w[j * N_OUT + i];
  }
}
__attribute__((noinline)) static void k_idxplus(const float *w, const float *s, int T, float *v, float *out, uint16_t *idx) {
  for (int i = 0; i < N_OUT; ++i) { v[i] = 0.0f; out[i] = 0.0f; }
  for (int t = 0; t < T; ++t) {
    int cnt = build_index(s + t * N_IN, idx, N_IN);
    float cur[N_OUT];
    for (int i = 0; i < N_OUT; ++i) cur[i] = 0.0f;
    for (int k = 0; k < cnt; ++k) {
      int j = idx[k];
      for (int i = 0; i < N_OUT; ++i) cur[i] += w[j * N_OUT + i];
    }
    for (int i = 0; i < N_OUT; ++i) {
      v[i] += cur[i];
      if (v[i] >= 1.0f) { out[i] += 1.0f; v[i] -= 1.0f; }
    }
  }
}
__attribute__((noinline)) static void k_nop() {}

static float checksum(const float *a, int n) { float s = 0.0f; for (int i = 0; i < n; ++i) s += a[i]; return s; }

static void *alloc_exact(size_t bytes, bool spiram, const char *tag) {
  uint32_t caps = spiram ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  void *p = heap_caps_aligned_alloc(16, bytes, caps);
  if (!p) { Serial.printf("ALLOC_FAIL,%s,%u\n", tag, (unsigned)bytes); Serial1.printf("ALLOC_FAIL,%s,%u\n", tag, (unsigned)bytes); while (true) delay(1000); }
  bool ok = spiram ? esp_ptr_external_ram(p) : esp_ptr_internal(p);
  Serial.printf("ALLOC,%s,%s,%p,%u,%d\n", tag, spiram ? "PSRAM" : "SRAM", p, (unsigned)bytes, (int)ok);
  Serial1.printf("ALLOC,%s,%s,%p,%u,%d\n", tag, spiram ? "PSRAM" : "SRAM", p, (unsigned)bytes, (int)ok);
  if (!ok) { Serial.println("ALLOC_WRONG_REGION"); Serial1.println("ALLOC_WRONG_REGION"); while (true) delay(1000); }
  return p;
}

static uint32_t run_once(int kernel, const float *w, const float *x, const float *s, const uint16_t *idx,
                         const int *cnt, int T, float *acc, float *v, float *out, uint16_t *idx_work) {
  uint32_t a = esp_cpu_get_cycle_count();
  if (kernel == K_NOP) k_nop();
  else if (kernel == K_ANN) k_ann(w, x, 1, acc);
  else if (kernel == K_DENSE) k_dense(w, s, T, acc);
  else if (kernel == K_SKIP) k_skip(w, s, T, acc);
  else if (kernel == K_IDX) k_idx(w, idx, cnt, T, acc);
  else k_idxplus(w, s, T, v, out, idx_work);
  uint32_t b = esp_cpu_get_cycle_count();
  g_sink += checksum(acc, N_OUT) + checksum(out, N_OUT);
  return b - a;
}

static const char *kernel_name(int k) {
  switch (k) { case K_ANN: return "K-ANN"; case K_DENSE: return "K-DENSE"; case K_SKIP: return "K-SKIP";
    case K_IDX: return "K-IDX"; case K_IDXPLUS: return "K-IDX+"; case K_NOP: return "K-NOP"; default: return "IDLE"; }
}
static int parse_kernel(const char *s) {
  if (!strcmp(s, "ANN")) return K_ANN;
  if (!strcmp(s, "DENSE")) return K_DENSE;
  if (!strcmp(s, "IDXPLUS")) return K_IDXPLUS;
  if (!strcmp(s, "IDX")) return K_IDX;
  if (!strcmp(s, "NOP")) return K_NOP;
  if (!strcmp(s, "IDLE")) return IDLE;
  return -1;
}

static void print_both(const char *s) { Serial1.print(s); Serial.print(s); }
static void printf_both(const char *fmt, ...) {
  char buf[512]; va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
  Serial1.print(buf); Serial.print(buf);
}

static void run_command(int kernel, int T, int rate_permille, bool spiram, int events) {
  printf_both("CMD,%d,%s,%d,%d,%s,%d\n", kernel, kernel_name(kernel), T, rate_permille, spiram ? "PSRAM" : "SRAM", events);
  if (kernel == IDLE) {
    for (int seg = 1; seg <= 7; ++seg) {
      delay(3000); digitalWrite(4, HIGH); delay(2000); digitalWrite(4, LOW);
      printf_both("SEG,%d,IDLE,repeats=1,total_cycles=0,avg_cycles=0,checksum=0\n", seg);
      delay(1000);
    }
    print_both("DONE\n"); return;
  }
  if (spiram && !psramFound()) { print_both("SKIP_PSRAM_NOT_FOUND\n"); print_both("DONE\n"); return; }
  float *w = (float *)alloc_exact((size_t)N_IN * N_OUT * sizeof(float), spiram, "weights");
  float *x = (float *)alloc_exact((size_t)MAX_T * N_IN * sizeof(float), false, "xreal");
  float *s = (float *)alloc_exact((size_t)MAX_T * N_IN * sizeof(float), false, "spikes");
  float *acc = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "acc");
  float *v = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "if_v");
  float *out = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "if_out");
  uint16_t *idx = (uint16_t *)alloc_exact((size_t)MAX_T * N_IN * sizeof(uint16_t), false, "idx");
  uint16_t *idx_work = (uint16_t *)alloc_exact((size_t)N_IN * sizeof(uint16_t), false, "idx_work");
  int cnt[MAX_T] = {0};
  for (int i = 0; i < N_OUT; ++i) { acc[i] = 0.0f; v[i] = 0.0f; out[i] = 0.0f; }
  g_rng = 0x12345678u;
  fill_weights(w, (size_t)N_IN * N_OUT);
  for (int t = 0; t < MAX_T; ++t) for (int j = 0; j < N_IN; ++j) x[t * N_IN + j] = randf();
  int Te = (kernel == K_ANN) ? 1 : T;
  if (Te < 1 || Te > MAX_T) Te = 1;
  make_spikes(s, Te, rate_permille / 1000.0f, N_IN, events);
  for (int t = 0; t < Te; ++t) cnt[t] = build_index(s + t * N_IN, idx + t * N_IN, N_IN);
  for (int seg = 1; seg <= 7; ++seg) {
    delay(3000);
    uint32_t total = 0, reps = 0; uint32_t start = micros();
    digitalWrite(4, HIGH);
    do {
      total += run_once(kernel, w, x, s, idx, cnt, Te, acc, v, out, idx_work);
      ++reps;
    } while ((uint32_t)(micros() - start) < 2000000u);
    digitalWrite(4, LOW);
    if (reps == 0) reps = 1;
    float avg = (float)total / (float)reps;
    printf_both("SEG,%d,%s,repeats=%u,total_cycles=%u,avg_cycles=%.3f,checksum=%.9g\n",
                seg, kernel_name(kernel), (unsigned)reps, (unsigned)total, avg,
                checksum(acc, N_OUT) + checksum(out, N_OUT));
    delay(1000);
  }
  free(w); free(x); free(s); free(acc); free(v); free(out); free(idx); free(idx_work);
  print_both("DONE\n");
}

static void selftest() {
  bool spiram = false;
  float *w = (float *)alloc_exact((size_t)N_IN * N_OUT * sizeof(float), spiram, "selftest_w");
  float *x = (float *)alloc_exact((size_t)MAX_T * N_IN * sizeof(float), false, "selftest_x");
  float *s = (float *)alloc_exact((size_t)MAX_T * N_IN * sizeof(float), false, "selftest_s");
  float *acc = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "selftest_acc");
  float *v = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "selftest_v");
  float *out = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "selftest_out");
  uint16_t *idx = (uint16_t *)alloc_exact((size_t)MAX_T * N_IN * sizeof(uint16_t), false, "selftest_idx");
  uint16_t *idx_work = (uint16_t *)alloc_exact((size_t)N_IN * sizeof(uint16_t), false, "selftest_idx_work");
  int cnt[MAX_T] = {0};
  g_rng = 0x12345678u; fill_weights(w, (size_t)N_IN * N_OUT);
  for (int t = 0; t < MAX_T; ++t) for (int j = 0; j < N_IN; ++j) x[t * N_IN + j] = randf();
  int T = 2; make_spikes(s, T, 0.10f, N_IN, 0);
  for (int t = 0; t < T; ++t) cnt[t] = build_index(s + t * N_IN, idx + t * N_IN, N_IN);
  k_dense(w, s, T, acc); float cd = checksum(acc, N_OUT);
  k_skip(w, s, T, acc); float cs = checksum(acc, N_OUT);
  k_idx(w, idx, cnt, T, acc); float ci = checksum(acc, N_OUT);
  k_idxplus(w, s, T, v, out, idx_work); float cp = checksum(out, N_OUT);
  k_ann(w, x, 1, acc); float ca = checksum(acc, N_OUT);
  float d1 = fabsf(cd - cs), d2 = fabsf(cs - ci);
  int pass = (d1 <= 1e-5f && d2 <= 1e-5f) ? 1 : 0;
  printf_both("SELFTEST,%dx%d,T=%d,PASS,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
              N_IN, N_OUT, T, pass, d1, d2, cd, cs, ci, cp, ca);
  free(w); free(x); free(s); free(acc); free(v); free(out); free(idx); free(idx_work);
}

void setup() {
  Serial.begin(921600); Serial.setTxTimeoutMs(0);
  Serial1.begin(921600, SERIAL_8N1, 18, 17);  // RX18, TX17
  setCpuFrequencyMhz(240);
  for (int p = 4; p <= 7; ++p) { pinMode(p, OUTPUT); digitalWrite(p, LOW); }
  print_both("SERIAL_BEGIN\n");
  printf_both("DIM,%d,%d\n", N_IN, N_OUT);
  selftest();
  print_both("READY\n");
}

static char line[160]; static int li = 0;
static void feed(char c) {
  if (c == '\n' || c == '\r') {
    if (li > 0) {
      line[li] = 0; li = 0;
      // RUN,KERNEL,T,RATE,STORAGE,EVENTS
      char *tok[6]; int n = 0; char *p = line;
      tok[n++] = p;
      while (*p && n < 6) { if (*p == ',') { *p = 0; tok[n++] = p + 1; } ++p; }
      if (n >= 5 && !strcmp(tok[0], "RUN")) {
        int k = parse_kernel(tok[1]);
        int T = atoi(tok[2]); int rate = atoi(tok[3]);
        bool spiram = !strcmp(tok[4], "PSRAM");
        int events = n >= 6 ? atoi(tok[5]) : 0;
        if (k >= 0) run_command(k, T, rate, spiram, events);
        else print_both("ERR,KERNEL\n");
      } else if (n >= 1 && !strcmp(tok[0], "PING")) {
        print_both("PONG\n");
      } else {
        print_both("ERR,CMD\n");
      }
    }
  } else if (li < (int)sizeof(line) - 1) line[li++] = c;
}

void loop() {
  while (Serial1.available()) feed((char)Serial1.read());
  while (Serial.available()) feed((char)Serial.read());
  delay(1);
}
