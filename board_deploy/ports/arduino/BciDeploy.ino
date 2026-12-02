// Arduino 适配层：适用于任何支持 Arduino 框架的开发板（ESP32 系列、RP2040、STM32duino、nRF52 等）。
// 只实现 bci_port.h 里的几个函数，推理和协议都在 core 目录的 C 代码里。
#include <Arduino.h>          // Arduino 基础接口
#include "bci_build_info.h"   // 构建时由电脑端工具生成：板型名、波特率、标记引脚
#include "bci_proto.h"        // 帧协议
#include "bci_port.h"         // 适配层接口
#include "bci_models.h"       // 模型清单

// 与电脑通信用的串口：默认是 USB 口（Serial）；测能耗时可改为普通串口（由 boards.json 的 data_uart 生成 BCI_DATA_UART）
#if BCI_DATA_UART
#define IO Serial1            // 普通串口 1（引脚见 BCI_UART_TX / BCI_UART_RX）
#else
#define IO Serial             // USB 口
#endif
static const int g_marker_pins[4] = BCI_MARKER_PINS;  // 4 个节点的标记引脚：模型、EEG 滤波、fNIRS 处理、特征；-1 表示不用

static bci_proto_t g_proto;   // 协议状态
static bool g_ready = false;  // 初始化是否成功

extern "C" void bci_port_write(const uint8_t *data, size_t n) {
  IO.write(data, n);          // 通过串口（或 USB 虚拟串口）发出
}

extern "C" uint32_t bci_port_micros(void) {
  return (uint32_t)micros();  // Arduino 的微秒计时
}

extern "C" void *bci_port_alloc(size_t bytes) {
#if defined(ESP32) && defined(BOARD_HAS_PSRAM)
  if (psramFound()) {                 // 有 PSRAM 时
    void *p = ps_malloc(bytes);       // 优先放到 PSRAM，留出内部 SRAM
    if (p) return p;                  // 成功就返回
  }
#endif
  return malloc(bytes);               // 否则用普通堆
}

extern "C" void bci_port_free(void *p) {
  free(p);                            // ps_malloc 与 malloc 申请的内存都用 free 释放
}

extern "C" int bci_port_board_info(char *buf, int cap) {
  long heap = -1, psram = -1;         // 空闲内存；不支持查询时记 -1
#if defined(ESP32)
  heap = (long)ESP.getFreeHeap();     // 内部堆空闲
  psram = (long)ESP.getFreePsram();   // PSRAM 空闲
#endif
  return snprintf(buf, cap, "\"board\":\"%s\",\"build\":\"%s\",\"cpu_hz\":%lu,\"free_heap\":%ld,\"free_psram\":%ld",
                  BCI_BOARD_NAME, BCI_BUILD_ID, (unsigned long)F_CPU, heap, psram);  // 板型、固件身份、主频、空闲内存
}

extern "C" void bci_port_marker(int node, int level) {
  if (node < 0 || node > 3 || g_marker_pins[node] < 0) return;  // 未配置该节点的引脚
  digitalWrite(g_marker_pins[node], level ? HIGH : LOW);         // 能耗测量时给仪器的对齐信号
}

void setup() {
#if defined(ESP32)
  IO.setRxBufferSize(16384);          // ESP32 加大接收缓冲，避免大帧丢字节（须在 begin 之前）
#endif
#if BCI_DATA_UART && defined(ESP32)
  IO.begin(BCI_SERIAL_BAUD, SERIAL_8N1, BCI_UART_RX, BCI_UART_TX);  // 普通串口：指定收发引脚
#else
  IO.begin(BCI_SERIAL_BAUD);          // 打开串口；USB 虚拟串口时波特率不影响速度
#endif
  for (int i = 0; i < 4; i++)         // 标记引脚设为输出、初始为低
    if (g_marker_pins[i] >= 0) { pinMode(g_marker_pins[i], OUTPUT); digitalWrite(g_marker_pins[i], LOW); }
  g_ready = (bci_proto_init(&g_proto) == 0);  // 申请缓冲区与临时区
}

void loop() {
  static uint8_t chunk[1024];         // 成块读取，比逐字节读快，减少接收缓冲溢出
  static uint32_t last_rx = 0;        // 最后一次收到数据的时间
  int n = IO.available();         // 已到达的字节数
  if (n > 0) {
    if (n > (int)sizeof(chunk)) n = sizeof(chunk);  // 一次最多读一块
    n = IO.read(chunk, n);        // 读入
    for (int i = 0; i < n; i++)       // 逐字节交给协议状态机
      if (g_ready) bci_proto_feed(&g_proto, chunk[i]);
    last_rx = millis();               // 记下时间
  } else if (g_ready && bci_proto_busy(&g_proto) && millis() - last_rx > 500) {
    bci_proto_reset(&g_proto);        // 帧收到一半停了 0.5 秒：说明有字节丢失，丢弃这一帧（第一步的推理帧由电脑端重发；数据流帧不重发，由电脑端判为失败）
  }
  if (!g_ready) {                     // 内存申请失败时，周期性提示（电脑端 HELLO 会超时并显示这段文字）
    static uint32_t last = 0;         // 上次提示时间
    if (millis() - last > 1000) { last = millis(); IO.println("BCI_INIT_FAILED: not enough memory"); }  // 每秒一次
  }
}
