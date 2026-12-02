// SPIKE-ENERGY：实验 A 单条件连续模式 + 计数模式（ESP32-S3 / Arduino-ESP32）
// 只改尺寸/条件参数，不改 K-IDX+ / K-DENSE / K-ANN 的循环体数学。
// 计时版 CFG_MODE=0；计数版 CFG_MODE=1。每次编译固定一个条件，见 build_all.py。
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_cpu.h>
#include <esp_memory_utils.h>
#include <esp_psram.h>
#include <math.h>

#ifndef CFG_MODE
#define CFG_MODE 0
#endif
#ifndef CFG_N_IN
#define CFG_N_IN 128
#endif
#ifndef CFG_N_OUT
#define CFG_N_OUT 128
#endif
#ifndef CFG_T
#define CFG_T 2
#endif
#ifndef CFG_RATE_PERMILLE
#define CFG_RATE_PERMILLE 200
#endif
#ifndef CFG_STORAGE
#define CFG_STORAGE 0
#endif
#ifndef CFG_KERNEL
#define CFG_KERNEL 4
#endif
#ifndef CFG_PID
#define CFG_PID 0
#endif
#ifndef CFG_EVENTS
#define CFG_EVENTS 0
#endif

#define N_IN CFG_N_IN
#define N_OUT CFG_N_OUT
#define MAX_T 4
#define IDLE 5
#define K_NOP 6

enum KernelId { K_ANN = 0, K_DENSE = 1, K_SKIP = 2, K_IDX = 3, K_IDXPLUS = 4 };
static const char *KERNEL_NAMES[] = {"K-ANN", "K-DENSE", "K-SKIP", "K-IDX", "K-IDX+", "IDLE", "K-NOP"};
static volatile float g_sink = 0.0f;
static uint32_t g_rng = 0x12345678u;

static inline uint32_t xorshift32() {
  uint32_t x = g_rng;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  g_rng = x;
  return x;
}
static inline float randf() { return (float)((int32_t)xorshift32()) / 2147483648.0f; }
static void fill_weights(float *w, size_t n) { for (size_t i = 0; i < n; ++i) w[i] = randf(); }

// 0/1 脉冲；total 默认由 rate 四舍五入，CFG_EVENTS>0 时用精确事件数（R1=4, R2=11）
static int make_spikes(float *s, int T, float rate, int pattern, int n, int exact_events) {
  int total = exact_events > 0 ? exact_events : (int)lroundf(rate * (float)n * (float)T);
  if (total > n * T) total = n * T;
  for (int i = 0; i < T * n; ++i) s[i] = 0.0f;
  if (total <= 0) return 0;
  if (pattern == 0) {
    int placed = 0, guard = 0;
    while (placed < total && guard++ < total * 100 + 1000) {
      int pos = (int)(xorshift32() % (uint32_t)(T * n));
      if (s[pos] == 0.0f) { s[pos] = 1.0f; ++placed; }
    }
  } else if (pattern == 1) {
    int active_steps = (total + n - 1) / n;
    if (active_steps < 1) active_steps = 1;
    if (active_steps > T) active_steps = T;
    int placed = 0, guard = 0;
    while (placed < total && guard++ < total * 100 + 1000) {
      int pos = (int)(xorshift32() % (uint32_t)(active_steps * n));
      if (s[pos] == 0.0f) { s[pos] = 1.0f; ++placed; }
    }
  } else {
    int ncols = (total + T - 1) / T;
    if (ncols < 1) ncols = 1;
    if (ncols > n) ncols = n;
    bool used[128] = {false};
    int got = 0;
    while (got < ncols) { int j = (int)(xorshift32() % (uint32_t)n); if (!used[j]) { used[j] = true; ++got; } }
    int left = total;
    for (int j = 0; j < n && left > 0; ++j) {
      if (!used[j]) continue;
      for (int t = 0; t < T && left > 0; ++t) { s[t * n + j] = 1.0f; --left; }
    }
  }
  return total;
}

static int build_index(const float *s, uint16_t *idx, int n) {
  int c = 0;
  for (int j = 0; j < n; ++j) if (s[j] != 0.0f) idx[c++] = (uint16_t)j;
  return c;
}

// ---- 以下三个内核循环体与原版相同，仅把 N 换成 N_IN/N_OUT ----
__attribute__((noinline)) static void k_ann(const float *w, const float *x, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < N_OUT; ++i) {
      float a = acc[i];
      for (int j = 0; j < N_IN; ++j) a += w[i * N_IN + j] * x[t * N_IN + j];
      acc[i] = a;
    }
  }
}
__attribute__((noinline)) static void k_dense(const float *w, const float *s, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int j = 0; j < N_IN; ++j) {
      float sv = s[t * N_IN + j];
      for (int i = 0; i < N_OUT; ++i) acc[i] += w[j * N_OUT + i] * sv;
    }
  }
}
__attribute__((noinline)) static void k_skip(const float *w, const float *s, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int j = 0; j < N_IN; ++j) {
      if (s[t * N_IN + j] == 0.0f) continue;
      for (int i = 0; i < N_OUT; ++i) acc[i] += w[j * N_OUT + i];
    }
  }
}
__attribute__((noinline)) static void k_idx(const float *w, const uint16_t *idx, const int *cnt, int T, float *acc) {
  for (int i = 0; i < N_OUT; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < cnt[t]; ++k) {
      int j = idx[t * N_IN + k];
      for (int i = 0; i < N_OUT; ++i) acc[i] += w[j * N_OUT + i];
    }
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

// 空内核：函数体为空；用于测每次 run_once 的固定开销（计时/求和/micros 仍照常）
__attribute__((noinline)) static void k_nop() {}

static float checksum(const float *a, int n) { float s = 0.0f; for (int i = 0; i < n; ++i) s += a[i]; return s; }

static uint32_t overhead_cycles() {
  uint32_t x[101];
  for (int i = 0; i < 101; ++i) { uint32_t a = esp_cpu_get_cycle_count(); uint32_t b = esp_cpu_get_cycle_count(); x[i] = b - a; }
  for (int i = 0; i < 101; ++i) for (int j = i + 1; j < 101; ++j) if (x[j] < x[i]) { uint32_t t = x[i]; x[i] = x[j]; x[j] = t; }
  return x[50];
}
static void *alloc_exact(size_t bytes, bool spiram, const char *tag) {
  uint32_t caps = spiram ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  void *p = heap_caps_aligned_alloc(16, bytes, caps);
  if (!p) { Serial.printf("ALLOC_FAIL,%s,%u\n", tag, (unsigned)bytes); Serial.flush(); while (true) delay(1000); }
  bool ok = spiram ? esp_ptr_external_ram(p) : esp_ptr_internal(p);
  Serial.printf("ALLOC,%s,%s,%p,%u,%d\n", tag, spiram ? "PSRAM" : "SRAM", p, (unsigned)bytes, (int)ok);
  if (!ok) { Serial.println("ALLOC_WRONG_REGION"); Serial.flush(); while (true) delay(1000); }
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

static void self_test(const float *w, const float *x, float *s, float *acc, float *v, float *out,
                      uint16_t *idx, uint16_t *idx_work, int T) {
  int cnt[MAX_T] = {0};
  make_spikes(s, T, CFG_RATE_PERMILLE / 1000.0f, 0, N_IN, CFG_EVENTS);
  for (int t = 0; t < T; ++t) cnt[t] = build_index(s + t * N_IN, idx + t * N_IN, N_IN);
  k_dense(w, s, T, acc); float cd = checksum(acc, N_OUT);
  k_skip(w, s, T, acc); float cs = checksum(acc, N_OUT);
  k_idx(w, idx, cnt, T, acc); float ci = checksum(acc, N_OUT);
  k_idxplus(w, s, T, v, out, idx_work); float cp = checksum(out, N_OUT);
  k_ann(w, x, 1, acc); float ca = checksum(acc, N_OUT);
  float d1 = fabsf(cd - cs), d2 = fabsf(cs - ci);
  int pass = (d1 <= 1e-5f && d2 <= 1e-5f) ? 1 : 0;
  Serial.printf("SELFTEST,%dx%d,T=%d,PASS,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", N_IN, N_OUT, T, pass, d1, d2, cd, cs, ci, cp, ca);
}

void setup() {
  Serial.begin(921600); delay(500);
  setCpuFrequencyMhz(240);
  for (int p = 4; p <= 7; ++p) { pinMode(p, OUTPUT); digitalWrite(p, LOW); }
  Serial.println("SPIKE_ENERGY_BEGIN");
  Serial.printf("PROFILE,%d,MODE,%d,N_IN,%d,N_OUT,%d,T,%d,RATE_PERMILLE,%d,STORAGE,%s,KERNEL,%s,EVENTS,%d\n",
                CFG_PID, CFG_MODE, N_IN, N_OUT, CFG_T, CFG_RATE_PERMILLE,
                CFG_STORAGE ? "PSRAM" : "SRAM", (CFG_KERNEL == IDLE ? "IDLE" : KERNEL_NAMES[CFG_KERNEL]), CFG_EVENTS);
  Serial.printf("FREQ,%lu,PSRAM,%d\n", (unsigned long)F_CPU, psramFound() ? 1 : 0);

  if (CFG_KERNEL == IDLE) {
    for (int seg = 1; seg <= 7; ++seg) {
      delay(3000);
      digitalWrite(4, HIGH); delay(2000); digitalWrite(4, LOW);
      Serial.printf("SEG,%d,IDLE,1,0,0,0.000000\n", seg);
      delay(1000);
    }
    Serial.println("SPIKE_ENERGY_END"); Serial.flush(); return;
  }

  bool spiram = CFG_STORAGE == 1;
  if (spiram && !psramFound()) { Serial.println("SKIP_PSRAM_NOT_FOUND"); return; }
  float *w = (float *)alloc_exact((size_t)N_IN * N_OUT * sizeof(float), spiram, "weights");
  float *x = (float *)alloc_exact((size_t)MAX_T * N_IN * sizeof(float), false, "xreal");
  float *s = (float *)alloc_exact((size_t)MAX_T * N_IN * sizeof(float), false, "spikes");
  float *acc = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "acc");
  float *v = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "if_v");
  float *out = (float *)alloc_exact((size_t)N_OUT * sizeof(float), false, "if_out");
  uint16_t *idx = (uint16_t *)alloc_exact((size_t)MAX_T * N_IN * sizeof(uint16_t), false, "idx");
  uint16_t *idx_work = (uint16_t *)alloc_exact((size_t)N_IN * sizeof(uint16_t), false, "idx_work");
  int cnt[MAX_T] = {0};

  g_rng = 0x12345678u;
  fill_weights(w, (size_t)N_IN * N_OUT);
  for (int t = 0; t < MAX_T; ++t) for (int j = 0; j < N_IN; ++j) x[t * N_IN + j] = randf();
  int T = (CFG_KERNEL == K_ANN) ? 1 : CFG_T;
  self_test(w, x, s, acc, v, out, idx, idx_work, T);

  make_spikes(s, T, CFG_RATE_PERMILLE / 1000.0f, 0, N_IN, CFG_EVENTS);
  for (int t = 0; t < T; ++t) cnt[t] = build_index(s + t * N_IN, idx + t * N_IN, N_IN);
  int active = 0; for (int t = 0; t < T; ++t) active += cnt[t];

  if (CFG_MODE == 1) {
    uint32_t cyc = run_once(CFG_KERNEL, w, x, s, idx, cnt, T, acc, v, out, idx_work);
    long adds = 0, mults = 0, skipped = 0;
    if (CFG_KERNEL == K_IDXPLUS) { adds = (long)active * N_OUT + (long)T * N_OUT; mults = 0; skipped = (long)T * N_IN - active; }
    else if (CFG_KERNEL == K_DENSE) { adds = (long)T * N_IN * N_OUT; mults = adds; skipped = 0; }
    else if (CFG_KERNEL == K_ANN) { adds = (long)N_IN * N_OUT; mults = adds; skipped = 0; }
    float rate = (CFG_KERNEL == K_ANN) ? 1.0f : (float)active / (float)(T * N_IN);
    Serial.printf("COUNT,%d,%dx%d,T=%d,%s,active=%d,total_positions=%d,skipped=%ld,adds=%ld,mults=%ld,rate=%.6f,cycles=%u,checksum=%.9g\n",
                  CFG_PID, N_IN, N_OUT, T, KERNEL_NAMES[CFG_KERNEL], active, T * N_IN, skipped, adds, mults, rate, (unsigned)cyc,
                  checksum(acc, N_OUT) + checksum(out, N_OUT));
    Serial.println("SPIKE_ENERGY_END"); Serial.flush(); return;
  }

  uint32_t ovh = overhead_cycles();
  Serial.printf("TIMING_OVERHEAD,%u\n", (unsigned)ovh);
  for (int seg = 1; seg <= 7; ++seg) {
    delay(3000);
    uint32_t total = 0, reps = 0;
    uint32_t start = micros();
    digitalWrite(4, HIGH);
    do {
      total += run_once(CFG_KERNEL, w, x, s, idx, cnt, T, acc, v, out, idx_work);
      ++reps;
    } while ((uint32_t)(micros() - start) < 2000000u);
    digitalWrite(4, LOW);
    if (reps == 0) reps = 1;
    float avg = (float)total / (float)reps;
    Serial.printf("SEG,%d,%s,repeats=%u,total_cycles=%u,avg_cycles=%.3f,checksum=%.9g\n",
                  seg, KERNEL_NAMES[CFG_KERNEL], (unsigned)reps, (unsigned)total, avg,
                  checksum(acc, N_OUT) + checksum(out, N_OUT));
    delay(1000);
  }
  Serial.println("SPIKE_ENERGY_END"); Serial.flush();
}

void loop() { delay(1000); }
