// SPIKE-K1 实验一：128x128 float32 标量内核扫描（Arduino-ESP32 / ESP32-S3）
// 说明：本工程沿用现有 board_deploy 的 Arduino-ESP32 3.3.12（其底层为 ESP-IDF 5.x）与 GPIO4-7 打点方式；
// 现有九路线固件不改。所有数组用 heap_caps_malloc 显式指定 INTERNAL/PSRAM，分配失败直接停机。
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_cpu.h>
#include <esp_memory_utils.h>
#include <esp_psram.h>

#define N 128                 // 主测矩阵边长
#define MAX_T 4               // 最大时间步
#define REPS 7                // 每条件重复次数
#define WARMUP 2              // 预热次数

enum KernelId { K_ANN = 0, K_DENSE = 1, K_SKIP = 2, K_IDX = 3, K_IDXPLUS = 4 };
enum PatternId { PAT_UNIFORM = 0, PAT_BURST = 1, PAT_SAMECOL = 2 };
static const char *KERNEL_NAMES[] = {"K-ANN", "K-DENSE", "K-SKIP", "K-IDX", "K-IDX+"};
static const char *PATTERN_NAMES[] = {"uniform", "burst", "samecol"};

static volatile float g_sink = 0.0f;  // 防止循环被优化掉
static uint32_t g_rng = 0x12345678u;  // 主机端用同一 xorshift32

static inline uint32_t xorshift32() {
  uint32_t x = g_rng;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  g_rng = x;
  return x;
}

// 与 Python 参考实现完全相同的 [-1,1] 权重
static inline float randf() {
  return (float)((int32_t)xorshift32()) / 2147483648.0f;
}

static void fill_weights(float *w, size_t n) {
  for (size_t i = 0; i < n; ++i) w[i] = randf();
}

// 生成 0/1 脉冲；total = round(rate*N*T)。三种模式总脉冲数相同。
static void make_spikes(float *s, int T, float rate, int pattern) {
  const int total = (int)lroundf(rate * (float)N * (float)T);
  for (int i = 0; i < T * N; ++i) s[i] = 0.0f;
  if (total <= 0) return;
  if (pattern == PAT_UNIFORM) {
    int placed = 0, guard = 0;
    while (placed < total && guard++ < total * 100 + 1000) {
      int pos = (int)(xorshift32() % (uint32_t)(T * N));
      if (s[pos] == 0.0f) { s[pos] = 1.0f; ++placed; }
    }
  } else if (pattern == PAT_BURST) {
    // 集中在前 ceil(total/N) 个时间步；100% 时自然占满全部 T 步
    int active_steps = (total + N - 1) / N;
    if (active_steps < 1) active_steps = 1;
    if (active_steps > T) active_steps = T;
    int placed = 0, guard = 0;
    while (placed < total && guard++ < total * 100 + 1000) {
      int pos = (int)(xorshift32() % (uint32_t)(active_steps * N));
      if (s[pos] == 0.0f) { s[pos] = 1.0f; ++placed; }
    }
  } else {  // 同一批列在时间上反复触发
    int ncols = (total + T - 1) / T;
    if (ncols < 1) ncols = 1;
    if (ncols > N) ncols = N;
    bool used[N] = {false};
    int got = 0;
    while (got < ncols) {
      int j = (int)(xorshift32() % (uint32_t)N);
      if (!used[j]) { used[j] = true; ++got; }
    }
    int left = total;
    for (int j = 0; j < N && left > 0; ++j) {
      if (!used[j]) continue;
      for (int t = 0; t < T && left > 0; ++t) { s[t * N + j] = 1.0f; --left; }
    }
  }
}

static int build_index(const float *s, uint16_t *idx) {
  int c = 0;
  for (int j = 0; j < N; ++j) if (s[j] != 0.0f) idx[c++] = (uint16_t)j;
  return c;
}

// K-ANN：行优先、实值输入；ANN 自己最高效的标量布局
__attribute__((noinline)) static void k_ann(const float *w, const float *x, int T, float *acc) {
  for (int i = 0; i < N; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < N; ++i) {
      float a = acc[i];
      for (int j = 0; j < N; ++j) a += w[i * N + j] * x[t * N + j];
      acc[i] = a;
    }
  }
}

// K-DENSE：列优先，0/1 也照常乘加
__attribute__((noinline)) static void k_dense(const float *w, const float *s, int T, float *acc) {
  for (int i = 0; i < N; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int j = 0; j < N; ++j) {
      float sv = s[t * N + j];
      for (int i = 0; i < N; ++i) acc[i] += w[j * N + i] * sv;
    }
  }
}

// K-SKIP：列优先，遇 0 跳过整列
__attribute__((noinline)) static void k_skip(const float *w, const float *s, int T, float *acc) {
  for (int i = 0; i < N; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int j = 0; j < N; ++j) {
      if (s[t * N + j] == 0.0f) continue;
      for (int i = 0; i < N; ++i) acc[i] += w[j * N + i];
    }
  }
}

// K-IDX：只遍历预生成索引（索引构建不计入本函数）
__attribute__((noinline)) static void k_idx(const float *w, const uint16_t *idx, const int *cnt, int T, float *acc) {
  for (int i = 0; i < N; ++i) acc[i] = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < cnt[t]; ++k) {
      int j = idx[t * N + k];
      for (int i = 0; i < N; ++i) acc[i] += w[j * N + i];
    }
  }
}

// K-IDX+：索引构建、清零、IF 更新与阈值判断全计时；软复位，每步每神经元最多 1 次
__attribute__((noinline)) static void k_idxplus(const float *w, const float *s, int T, float *v, float *out, uint16_t *idx) {
  for (int i = 0; i < N; ++i) { v[i] = 0.0f; out[i] = 0.0f; }
  for (int t = 0; t < T; ++t) {
    int cnt = build_index(s + t * N, idx);
    float cur[N];
    for (int i = 0; i < N; ++i) cur[i] = 0.0f;
    for (int k = 0; k < cnt; ++k) {
      int j = idx[k];
      for (int i = 0; i < N; ++i) cur[i] += w[j * N + i];
    }
    for (int i = 0; i < N; ++i) {
      v[i] += cur[i];
      if (v[i] >= 1.0f) { out[i] += 1.0f; v[i] -= 1.0f; }
    }
  }
}

static float checksum(const float *a, int n) {
  float s = 0.0f;
  for (int i = 0; i < n; ++i) s += a[i];
  return s;
}

static uint32_t overhead_cycles() {
  uint32_t x[101];
  for (int i = 0; i < 101; ++i) {
    uint32_t a = esp_cpu_get_cycle_count();
    uint32_t b = esp_cpu_get_cycle_count();
    x[i] = b - a;
  }
  for (int i = 0; i < 101; ++i) for (int j = i + 1; j < 101; ++j) if (x[j] < x[i]) { uint32_t t = x[i]; x[i] = x[j]; x[j] = t; }
  return x[50];
}

static void *alloc_exact(size_t bytes, bool spiram, const char *tag) {
  uint32_t caps = spiram ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  void *p = heap_caps_aligned_alloc(16, bytes, caps);
  if (!p) {
    Serial.printf("ALLOC_FAIL,%s,%u\n", tag, (unsigned)bytes); Serial.flush(); while (true) delay(1000);
  }
  bool ok = spiram ? esp_ptr_external_ram(p) : esp_ptr_internal(p);
  Serial.printf("ALLOC,%s,%s,%p,%u,%d\n", tag, spiram ? "PSRAM" : "SRAM", p, (unsigned)bytes, (int)ok);
  if (!ok) { Serial.println("ALLOC_WRONG_REGION"); Serial.flush(); while (true) delay(1000); }
  return p;
}

static uint32_t run_once(int kernel, const float *w, const float *x, const float *s, const uint16_t *idx,
                         const int *cnt, int T, float *acc, float *v, float *out, uint16_t *idx_work) {
  uint32_t a = esp_cpu_get_cycle_count();
  if (kernel == K_ANN) k_ann(w, x, T, acc);
  else if (kernel == K_DENSE) k_dense(w, s, T, acc);
  else if (kernel == K_SKIP) k_skip(w, s, T, acc);
  else if (kernel == K_IDX) k_idx(w, idx, cnt, T, acc);
  else k_idxplus(w, s, T, v, out, idx_work);
  uint32_t b = esp_cpu_get_cycle_count();
  g_sink += checksum(acc, N) + checksum(out, N);
  return b - a;
}

void setup() {
  Serial.begin(921600); delay(500);
  setCpuFrequencyMhz(240);
  for (int p = 4; p <= 7; ++p) pinMode(p, OUTPUT);  // 与现有上板工程一致的 4 个标记脚
  for (int p = 4; p <= 7; ++p) digitalWrite(p, LOW);
  Serial.println("SPIKE_K1_BEGIN");
  Serial.printf("BOARD,%s,%lu\n", "ESP32-S3", (unsigned long)F_CPU);
  size_t max_internal = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  Serial.printf("MAX_INTERNAL_BLOCK,%u,PSRAM,%d,%u\n", (unsigned)max_internal, psramFound() ? 1 : 0,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  Serial.printf("MATRIX_BYTES,%u\n", (unsigned)(N * N * sizeof(float)));
  uint32_t ovh = overhead_cycles();
  Serial.printf("TIMING_OVERHEAD,%u\n", (unsigned)ovh);

  for (int storage = 0; storage < 2; ++storage) {
    bool spiram = (storage == 1);
    if (spiram && !psramFound()) { Serial.println("SKIP_PSRAM_NOT_FOUND"); continue; }
    float *w = (float *)alloc_exact((size_t)N * N * sizeof(float), spiram, "weights128");
    // 自检和扫描共用的内部缓冲（索引/输入/累加器始终在内部 SRAM，避免把控制开销混进 PSRAM 访问）
    float *x = (float *)alloc_exact((size_t)MAX_T * N * sizeof(float), false, "xreal");
    float *s = (float *)alloc_exact((size_t)MAX_T * N * sizeof(float), false, "spikes");
    float *acc = (float *)alloc_exact((size_t)N * sizeof(float), false, "acc");
    float *v = (float *)alloc_exact((size_t)N * sizeof(float), false, "if_v");
    float *out = (float *)alloc_exact((size_t)N * sizeof(float), false, "if_out");
    uint16_t *idx = (uint16_t *)alloc_exact((size_t)MAX_T * N * sizeof(uint16_t), false, "idx");
    uint16_t *idx_work = (uint16_t *)alloc_exact((size_t)N * sizeof(uint16_t), false, "idx_work");
    int cnt[MAX_T];
    g_rng = 0x12345678u;
    fill_weights(w, (size_t)N * N);
    for (int t = 0; t < MAX_T; ++t) for (int j = 0; j < N; ++j) x[t * N + j] = randf();
    // 自检：T=2、10% 均匀
    make_spikes(s, 2, 0.10f, PAT_UNIFORM);
    for (int t = 0; t < 2; ++t) cnt[t] = build_index(s + t * N, idx + t * N);
    k_dense(w, s, 2, acc); float cd = checksum(acc, N);
    k_skip(w, s, 2, acc); float cs = checksum(acc, N);
    k_idx(w, idx, cnt, 2, acc); float ci = checksum(acc, N);
    k_idxplus(w, s, 2, v, out, idx_work);
    float d1 = fabsf(cd - cs), d2 = fabsf(cs - ci);
    int pass = (d1 <= 1e-5f && d2 <= 1e-5f) ? 1 : 0;
    Serial.printf("SELFTEST,%s,PASS,%d,%.9g,%.9g,%.9g\n", spiram ? "PSRAM" : "SRAM", pass, d1, d2, checksum(out, N));
    Serial.print("IFVEC,"); Serial.print(spiram ? "PSRAM" : "SRAM");
    for (int i = 0; i < N; ++i) { Serial.print(","); Serial.print(out[i], 3); }
    Serial.println();
    // 扫描
    const float rates[] = {0.0f, 0.02f, 0.05f, 0.10f, 0.20f, 0.40f, 0.70f, 1.00f};
    const int Ts[] = {1, 2, 4};
    for (int ti = 0; ti < 3; ++ti) {
      int T = Ts[ti];
      for (int pat = 0; pat < 3; ++pat) {
        for (int ri = 0; ri < 8; ++ri) {
          make_spikes(s, T, rates[ri], pat);
          for (int t = 0; t < T; ++t) cnt[t] = build_index(s + t * N, idx + t * N);
          for (int k = 0; k < 5; ++k) {
            for (int wu = 0; wu < WARMUP; ++wu) { run_once(k, w, x, s, idx, cnt, T, acc, v, out, idx_work); }
            for (int rep = 0; rep < REPS; ++rep) {
              digitalWrite(4, HIGH);
              uint32_t cyc = run_once(k, w, x, s, idx, cnt, T, acc, v, out, idx_work);
              digitalWrite(4, LOW);
              if (cyc > ovh) cyc -= ovh; else cyc = 0;
              Serial.printf("CYCLE,%s,%d,%d,%s,%s,%d,%u,%.9g,%.9g\n", spiram ? "PSRAM" : "SRAM", T,
                            (int)lroundf(rates[ri] * 100.0f), PATTERN_NAMES[pat], KERNEL_NAMES[k], rep + 1,
                            (unsigned)cyc, checksum(acc, N), checksum(out, N));
            }
          }
        }
      }
    }
    free(w); free(x); free(s); free(acc); free(v); free(out); free(idx); free(idx_work);
  }

  // 256x256 只有在内部最大连续块确实放得下时才做一次扩展测试
  size_t need = (size_t)256 * 256 * sizeof(float);
  size_t max_internal2 = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  Serial.printf("BIG_MATRIX,MAX_INTERNAL,%u,NEED,%u\n", (unsigned)max_internal2, (unsigned)need);
  if (max_internal2 > need + 4096) {
    float *w2 = (float *)alloc_exact(need, false, "weights256");
    fill_weights(w2, 256 * 256);
    Serial.printf("BIG_MATRIX,TESTED,256,SRAM,CHECKSUM,%.9g\n", checksum(w2, 256 * 256));
    free(w2);
  } else if (psramFound()) {
    float *w2 = (float *)alloc_exact(need, true, "weights256");
    fill_weights(w2, 256 * 256);
    Serial.printf("BIG_MATRIX,TESTED,256,PSRAM_EXT,CHECKSUM,%.9g\n", checksum(w2, 256 * 256));
    free(w2);
  } else {
    Serial.println("BIG_MATRIX,SKIPPED_INTERNAL_TOO_SMALL_AND_NO_PSRAM");
  }
  Serial.println("SPIKE_K1_END");
  Serial.flush();
}

void loop() { delay(1000); }