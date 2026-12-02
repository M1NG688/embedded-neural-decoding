// 实验 C：5 种等待状态的整板功率。只编译；不烧录。
// S1 240MHz 轮询等待；S2 80MHz 轮询；S3 100ms 浅睡+1ms 空计算；S4 20s 浅睡；S5 20s 深睡。
// 3 轮；深睡用 RTC 内存续跑；GPIO4 用状态前 n 个 5ms 脉冲标记。
#include <Arduino.h>
#include <esp_sleep.h>
#include <esp_system.h>
#include <esp_heap_caps.h>
#include <driver/gpio.h>
#include <WiFi.h>

RTC_DATA_ATTR int g_round = 0;
RTC_DATA_ATTR int g_state = 1;
RTC_DATA_ATTR bool g_resume = false;
RTC_DATA_ATTR uint32_t g_wake_count = 0;

static void out(const char *s) { Serial.print(s); Serial1.print(s); }
static void outf(const char *fmt, ...) {
  char b[256]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof(b), fmt, ap); va_end(ap);
  out(b);
}

static void marker_pulses(int n) {
  for (int i = 0; i < n; ++i) { digitalWrite(4, HIGH); delay(5); digitalWrite(4, LOW); delay(5); }
  digitalWrite(4, HIGH);  // 状态保持高电平，便于 PPK2 切段
}

static void wait_poll_20s() {
  uint32_t t0 = millis();
  while (millis() - t0 < 20000) {
    // 与 BciDeploy loop 一样轮询串口；不计算
    while (Serial.available()) (void)Serial.read();
    while (Serial1.available()) (void)Serial1.read();
  }
  digitalWrite(4, LOW);
}

static void wait_busy_1ms() {
  uint32_t t0 = micros(); volatile uint32_t x = 0;
  while (micros() - t0 < 1000) x++;
}

static void light_sleep_100ms(int *wakes) {
  gpio_hold_en(GPIO_NUM_4);
  for (int i = 0; i < 200; ++i) {  // 200 × 100 ms = 20 s；不依赖 light sleep 中的 millis
    esp_sleep_enable_timer_wakeup(100000);  // 100 ms
    esp_light_sleep_start();
    wait_busy_1ms();
    ++(*wakes);
  }
  digitalWrite(4, LOW);
  gpio_hold_dis(GPIO_NUM_4);
}

static void light_sleep_20s() {
  gpio_hold_en(GPIO_NUM_4);
  esp_sleep_enable_timer_wakeup(20000000);  // 20 s
  esp_light_sleep_start();
  digitalWrite(4, LOW);
  gpio_hold_dis(GPIO_NUM_4);
}

static void deep_sleep_20s(int next_round, int next_state) {
  g_round = next_round; g_state = next_state; g_resume = true;
  gpio_hold_en(GPIO_NUM_4);
  gpio_deep_sleep_hold_en();
  esp_sleep_enable_timer_wakeup(20000000);  // 20 s
  esp_deep_sleep_start();
}

static void run_state(int st, int round) {
  uint64_t t0 = esp_timer_get_time(); int wakes = 0;
  marker_pulses(st);
  if (st == 1) { setCpuFrequencyMhz(240); wait_poll_20s(); }
  else if (st == 2) { setCpuFrequencyMhz(80); wait_poll_20s(); setCpuFrequencyMhz(240); }
  else if (st == 3) { setCpuFrequencyMhz(240); light_sleep_100ms(&wakes); }
  else if (st == 4) { setCpuFrequencyMhz(240); light_sleep_20s(); }
  else if (st == 5) {
    outf("STATE,5,%d,20000,0\n", round);  // 深睡不返回；先报计划时长
    Serial.flush();
    deep_sleep_20s(round == 3 ? 4 : round + 1, 1);  // 不返回
  }
  uint32_t dur = (uint32_t)((esp_timer_get_time() - t0) / 1000);
  outf("STATE,%d,%d,%lu,%d\n", st, round, (unsigned long)dur, wakes);
  Serial.flush();
}

void setup() {
  Serial.begin(921600); Serial.setTxTimeoutMs(0);
  Serial1.begin(921600, SERIAL_8N1, 18, 17);  // RX18, TX17
  setCpuFrequencyMhz(240);
  pinMode(4, OUTPUT); digitalWrite(4, LOW);
  WiFi.mode(WIFI_OFF);  // 不启用 Wi-Fi；不初始化蓝牙
  gpio_hold_dis(GPIO_NUM_4);
  gpio_deep_sleep_hold_dis();
  out("SLEEP_POWER_BEGIN\n");
  int round, st;
  if (g_resume) { round = g_round; st = g_state; g_resume = false; }
  else { round = 1; st = 1; g_round = 1; g_state = 1; }
  outf("RESUME,%d,%d\n", round, st);
  if (round > 3) { out("ALL_DONE\n"); return; }
  for (; round <= 3; ++round) {
    if (st < 1) st = 1;
    for (; st <= 5; ++st) {
      run_state(st, round);
      if (st == 5) break;  // deep sleep 不返回
    }
    st = 1;
  }
  out("ALL_DONE\n");
}

void loop() { delay(1000); }
