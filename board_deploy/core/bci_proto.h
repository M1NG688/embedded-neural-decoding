/* 电脑与开发板之间的帧协议。
   帧格式：'B' 'C' | 类型 1 字节 | 序号 1 字节 | 负载长度 4 字节（小端）| 负载 | CRC-16/CCITT-FALSE 2 字节（小端，覆盖类型到负载末尾）。 */
#ifndef BCI_PROTO_H
#define BCI_PROTO_H

#include <stdint.h>  /* 定长整数 */

#ifdef __cplusplus
extern "C" {
#endif

#define BCI_T_HELLO 0x01      /* 电脑 → 板：询问开发板信息与模型清单 */
#define BCI_T_INFER 0x02      /* 电脑 → 板：负载 = 模型号 u16 + 输入个数 u32 + 输入（float32 小端） */
#define BCI_T_HELLO_R 0x81    /* 板 → 电脑：JSON 文本 */
#define BCI_T_INFER_R 0x82    /* 板 → 电脑：状态 i32 + 输出 f32 + 推理耗时（微秒）u32 */
#define BCI_T_ERROR 0xFF      /* 板 → 电脑：错误码 i32 + 说明文本 */
/* 第二步：原始数据流 */
#define BCI_T_SESSION 0x10    /* 电脑 → 板：一段记录开始（清空滤波状态与试次），无负载 */
#define BCI_T_TRIAL 0x11      /* 电脑 → 板：预告试次 = 编号 u32 + EEG 开始时刻 f64（毫秒）+ fNIRS 开始时刻 f64 + 模型数 u16 + 模型号 u16×n */
#define BCI_T_EEG 0x12        /* 电脑 → 板：首样本序号 u32 + 样本数 u16 + 数据 float32（样本 × 通道） */
#define BCI_T_NIRS 0x13       /* 电脑 → 板：同上，fNIRS 光强 */
#define BCI_T_STATS 0x14      /* 电脑 → 板：查询各节点累计耗时，无负载 */
#define BCI_T_RESULT 0x90     /* 板 → 电脑：一个试次、一个模型的结果（见 bci_proto.c send_result） */
#define BCI_T_ACK 0x92        /* 板 → 电脑：对 0x10–0x13 的确认 = 原类型 u8 + 状态 i8 + 已收 EEG 样本 u32 + 已收 fNIRS 样本 u32 */
#define BCI_T_STATS_R 0x94    /* 板 → 电脑：累计统计（见 bci_proto.c handle_stats） */
#define BCI_STREAM_MAX_SAMPLES 64  /* 每个 EEG / fNIRS 数据帧最多的样本数（电脑端回放每帧 20 个 EEG、1 个 fNIRS 样本） */

/* 接收状态机 */
typedef struct {
    int state;           /* 当前在读帧的哪一部分 */
    uint8_t type, seq;   /* 本帧类型与序号 */
    uint32_t len, got;   /* 负载长度与已收字节数 */
    uint16_t crc_rx;     /* 收到的校验 */
    uint8_t *buf;        /* 负载缓冲区 */
    uint32_t cap;        /* 缓冲区容量 */
    float *scratch;      /* 推理临时区 */
    int stream_ok;       /* 第二步数据流是否可用 */
} bci_proto_t;

/* 初始化：申请负载缓冲区与推理临时区（大小按全部模型的最大需求计算）。返回 0 表示成功。 */
int bci_proto_init(bci_proto_t *p);
/* 喂入一个收到的字节；收齐一帧时自动处理并回复 */
void bci_proto_feed(bci_proto_t *p, uint8_t byte);
/* 帧收到一半就中断时（数据丢失），丢弃这一帧、重新等待帧头 */
void bci_proto_reset(bci_proto_t *p);
/* 是否正在收一帧（用来判断是否需要超时复位） */
int bci_proto_busy(const bci_proto_t *p);

#ifdef __cplusplus
}
#endif

#endif /* BCI_PROTO_H */
