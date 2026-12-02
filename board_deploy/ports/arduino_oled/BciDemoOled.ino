// OLED 演示固件：在 BciDeploy.ino 的基础上，加一块 128×64 OLED 中文显示。
// 推理核心与协议（core 目录）一行不改；显示层只"旁听"进出的帧：
//   收到的试次预告与数据帧 → 当前试次、采集进度；发出的结果帧 → 预测、对错、累计正确率、延迟。
// 只用于演示。测能耗、内存、时延时用 BciDeploy.ino（没有屏幕，不占额外的电和时间）。
#include <Arduino.h>          // Arduino 基础接口
#include <Wire.h>             // I2C
#include <U8g2lib.h>          // OLED 驱动与中文字库
#include "bci_build_info.h"   // 构建时生成：板型名、波特率、OLED 引脚与型号
#include "bci_proto.h"        // 帧协议
#include "bci_port.h"         // 适配层接口
#include "bci_models.h"       // 模型清单（取模型名）

#define IO Serial             // 演示只用 USB 口

// OLED：默认 SSD1306（0.96 寸常见），1.3 寸屏多为 SH1106，由构建脚本的 --oled 选择
#if BCI_OLED_SH1106
static U8G2_SH1106_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE);
#else
static U8G2_SSD1306_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE);
#endif

static bci_proto_t g_proto;   // 协议状态
static bool g_ready = false;  // 初始化是否成功

// ---------------------------------------------------------------- 显示状态
static struct {
  bool has_trial;             // 是否已有试次
  uint32_t trial_id;          // 当前试次编号（演示脚本把真实标签编码在百万位：标签 × 1000000 + 原编号）
  double onset_s;             // 任务开始时刻（EEG 时间轴，秒）
  double data_s;              // 已收到数据的最新时刻（秒）
  int stage;                  // 0 等待试次、1 参考期、2 采集中、3 计算中、4 完成
  int model;                  // 最近一个结果的模型号（-1 为尚无）
  bool pred_ma, correct, accepted;  // 预测是否为心算、是否正确、是否满足接受条件
  float tail_ms;              // 数据齐全 → 结果就绪（毫秒）
  int n_done, n_right;        // 累计：同一模型（被试 × 路线 × 场景）下的完成数与正确数
  bool dirty;                 // 需要刷新
} D = {false, 0, 0, 0, 0, -1, false, false, false, 0, 0, 0, true};

// ---------------------------------------------------------------- 帧旁听（只解析，不校验 CRC：显示尽力而为，判定以电脑端为准）
struct Sniff {
  int st = 0;                 // 0 等 'B'、1 等 'C'、2–7 帧头、8 负载、9–10 校验
  uint8_t type = 0;           // 帧类型
  uint32_t len = 0, got = 0;  // 负载长度、已收字节
  uint8_t pay[32];            // 负载前 32 字节（够用）
};
static Sniff g_in, g_out;     // 收到的帧、发出的帧

static void on_frame(uint8_t type, const uint8_t *p, uint32_t n);

static void sniff(Sniff &s, uint8_t b) {
  switch (s.st) {
    case 0: s.st = (b == 'B') ? 1 : 0; break;
    case 1: s.st = (b == 'C') ? 2 : (b == 'B' ? 1 : 0); break;
    case 2: s.type = b; s.st = 3; break;                  // 类型
    case 3: s.st = 4; s.len = 0; break;                   // 序号（不用）
    case 4: case 5: case 6: case 7:
      s.len |= (uint32_t)b << (8 * (s.st - 4));           // 长度（小端）
      s.st++;
      if (s.st == 8) { s.got = 0; if (s.len == 0) s.st = 9; else if (s.len > (1u << 20)) s.st = 0; }  // 异常长度：放弃
      break;
    case 8:
      if (s.got < sizeof s.pay) s.pay[s.got] = b;         // 只留前 32 字节
      if (++s.got >= s.len) s.st = 9;
      break;
    case 9: s.st = 10; break;                             // 校验低字节
    case 10:                                              // 校验高字节：一帧结束
      on_frame(s.type, s.pay, s.len < sizeof s.pay ? s.len : sizeof s.pay);
      s.st = 0; break;
  }
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

static void on_frame(uint8_t type, const uint8_t *p, uint32_t n) {
  if (type == 0x11 && n >= 20) {                          // 试次预告：编号、EEG 与 fNIRS 任务开始（毫秒）
    double te; memcpy(&te, p + 4, 8);
    D.has_trial = true; D.trial_id = rd32(p); D.onset_s = te / 1000.0; D.stage = 1; D.dirty = true;
    if (n >= 24) {                                        // 第一个模型号：换了被试、路线或场景时累计清零
      int m = rd16(p + 22);
      if (m != D.model) { D.model = m; D.n_done = D.n_right = 0; }
    }
  } else if (type == 0x12 && n >= 6) {                    // EEG 数据：首样本号、个数（200 Hz）
    double t = (rd32(p) + rd16(p + 4)) / 200.0;
    if (t > D.data_s) D.data_s = t;
  } else if (type == 0x13 && n >= 6) {                    // fNIRS 数据（10 Hz）
    double t = (rd32(p) + rd16(p + 4)) / 10.0;
    if (t > D.data_s) D.data_s = t;
  } else if (type == 0x10) {                              // 新的一段记录：数据时间从 0 开始
    D.data_s = 0; D.dirty = true;
  } else if (type == 0x90 && n >= 32) {                   // 结果
    uint32_t tid = rd32(p); int model = rd16(p + 4); bool acc = p[6]; int8_t st = (int8_t)p[7];
    float v; memcpy(&v, p + 8, 4);
    if (model != D.model) { D.model = model; D.n_done = D.n_right = 0; }  // 换了被试、路线或场景：累计清零
    D.accepted = acc && st == 0;
    if (D.accepted) {
      bool lin = bci_models[model].kind == BCI_KIND_LIN || bci_models[model].kind == BCI_KIND_LIN_DEC;  // 传统路线输出决策值
      D.pred_ma = lin ? (v > 0.0f) : (v > 0.5f);          // 心算 = 1（与离线判别界相同）
      D.correct = D.pred_ma == (tid / 1000000u == 1);      // 演示脚本编码的真实标签
      D.n_done++; D.n_right += D.correct;
    }
    D.tail_ms = rd32(p + 24) / 1000.0f;
    D.trial_id = tid; D.stage = 4; D.dirty = true;
  }
}

// ---------------------------------------------------------------- 显示
// 路线短名（与第一、二阶段的路线编号对应）
static const char *route_name(const char *r) {
  if (!strcmp(r, "A-E1-LDA")) return "A 频带能量-LDA";
  if (!strcmp(r, "B-N1-LDA")) return "B 均值斜率-LDA";
  if (!strcmp(r, "C-E1-N3-DEC-LDA")) return "C 能量+模板 决策";
  if (!strcmp(r, "R1-A")) return "A EEGNet";
  if (!strcmp(r, "R2-B")) return "B fNIRSNet";
  if (!strcmp(r, "R1-C-DEC")) return "C 双EEGNet 决策";
  return r;
}

static void draw_check(int x, int y, bool ok) {           // ✓ / ✗（字库里没有这两个符号，用线条画）
  if (ok) { oled.drawLine(x, y - 4, x + 3, y); oled.drawLine(x + 3, y, x + 10, y - 9); }
  else { oled.drawLine(x, y - 9, x + 9, y); oled.drawLine(x + 9, y - 9, x, y); }
}

static void redraw() {
  char line[64];
  oled.clearBuffer();
  if (!g_ready) { oled.drawUTF8(0, 12, "初始化失败"); oled.sendBuffer(); return; }
  uint32_t base = D.trial_id % 1000000u;                  // 原编号：被试 × 10000 + 原始段号 × 100 + 段内序号
  int subj = base / 10000, sess = (base / 100) % 100, k = base % 100;
  const char *mname = D.model >= 0 ? bci_models[D.model].name : "";  // 例如 T1_s05/A-E1-LDA
  bool t2 = !strncmp(mname, "T2", 2);
  const char *slash = strchr(mname, '/');
  oled.drawUTF8(0, 12, D.model >= 0 && slash ? route_name(slash + 1) : "等待电脑端…");   // 第 1 行：组与路线
  if (D.has_trial) {                                      // 第 2 行：场景、被试、试次
    int idx = t2 ? k : (sess / 2 - 1) * 20 + k, tot = t2 ? 20 : 60;  // T1 用原始段 2、4、6 共 60 次；T2 只用段 6 的 20 次
    snprintf(line, sizeof line, "%s 被试%02d %d/%d", t2 ? "被试内" : "跨被试", subj, idx, tot);
    oled.drawUTF8(0, 25, line);
  }
  if (D.model >= 0 && D.stage == 4) {                     // 第 3 行：预测与对错
    if (D.accepted) {
      snprintf(line, sizeof line, "预测:%s", D.pred_ma ? "心算" : "休息");
      oled.drawUTF8(0, 38, line);
      draw_check(70, 37, D.correct);
    } else {
      oled.drawUTF8(0, 38, "未接受(有效通道不足)");
    }
  }
  if (D.n_done > 0) {                                     // 第 4 行：累计
    snprintf(line, sizeof line, "累计%d/%d(%d%%)", D.n_right, D.n_done, (int)(100.0f * D.n_right / D.n_done + 0.5f));
    oled.drawUTF8(0, 51, line);
  }
  switch (D.stage) {                                      // 第 5 行：阶段
    case 1: case 2: {
      double el = D.data_s - D.onset_s;                   // 任务开始后已采集的秒数
      if (el < 0) oled.drawUTF8(0, 64, "参考期…");
      else { snprintf(line, sizeof line, "采集 %d/10秒", el > 10 ? 10 : (int)el); oled.drawUTF8(0, 64, line); }
      break;
    }
    case 3: oled.drawUTF8(0, 64, "计算中…"); break;
    case 4: snprintf(line, sizeof line, "完成 延迟%.1fms", D.tail_ms); oled.drawUTF8(0, 64, line); break;
    default: break;
  }
  oled.sendBuffer();
}

// ---------------------------------------------------------------- 适配层
extern "C" void bci_port_write(const uint8_t *data, size_t n) {
  IO.write(data, n);
  for (size_t i = 0; i < n; i++) sniff(g_out, data[i]);   // 旁听发出的帧（结果）
}
extern "C" uint32_t bci_port_micros(void) { return (uint32_t)micros(); }
extern "C" void *bci_port_alloc(size_t bytes) {
#if defined(ESP32) && defined(BOARD_HAS_PSRAM)
  if (psramFound()) { void *p = ps_malloc(bytes); if (p) return p; }  // 优先 PSRAM
#endif
  return malloc(bytes);
}
extern "C" void bci_port_free(void *p) { free(p); }
extern "C" int bci_port_board_info(char *buf, int cap) {
  return snprintf(buf, cap, "\"board\":\"%s\",\"build\":\"%s\",\"cpu_hz\":%lu,\"demo\":\"oled\"", BCI_BOARD_NAME, BCI_BUILD_ID, (unsigned long)F_CPU);
}
extern "C" void bci_port_marker(int node, int level) { (void)node; (void)level; }  // 演示固件不输出标记

void setup() {
  IO.setRxBufferSize(16384);
  IO.begin(BCI_SERIAL_BAUD);
  Wire.begin(BCI_OLED_SDA, BCI_OLED_SCL);                 // I2C 引脚
  oled.setBusClock(400000);                               // 400 kHz，一次整屏刷新约 25 毫秒
  oled.begin();
  oled.enableUTF8Print();
  oled.setFont(u8g2_font_wqy12_t_gb2312);                 // 12 点阵中文字库
  g_ready = (bci_proto_init(&g_proto) == 0);
  redraw();
}

void loop() {
  static uint8_t chunk[1024];
  static uint32_t last_rx = 0, last_draw = 0;
  int n = IO.available();
  if (n > 0) {
    if (n > (int)sizeof(chunk)) n = sizeof(chunk);
    n = IO.read(chunk, n);
    for (int i = 0; i < n; i++) {
      sniff(g_in, chunk[i]);                              // 旁听收到的帧
      if (g_ready) bci_proto_feed(&g_proto, chunk[i]);
    }
    last_rx = millis();
  } else if (g_ready && bci_proto_busy(&g_proto) && millis() - last_rx > 500) {
    bci_proto_reset(&g_proto);
  }
  if (D.stage == 1 || D.stage == 2) {                     // 采集进度：数据到达任务窗末尾后进入"计算中"
    double el = D.data_s - D.onset_s;
    int s2 = el >= 10.0 ? 3 : (el >= 0 ? 2 : 1);
    if (s2 != D.stage) { D.stage = s2; D.dirty = true; }
  }
  if (millis() - last_draw > 250 && (D.dirty || D.stage == 1 || D.stage == 2)) {  // 最多每秒刷新 4 次，不拖慢数据流
    redraw(); D.dirty = false; last_draw = millis();
  }
}
