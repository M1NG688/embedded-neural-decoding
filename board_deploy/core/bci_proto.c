/* 帧协议的实现：收帧、校验、调用推理核心、回复。只依赖适配层接口 bci_port.h。 */
#include <stdio.h>       /* snprintf */
#include <string.h>      /* memcpy */
#include "bci_proto.h"   /* 协议定义 */
#include "bci_models.h"  /* 推理核心 */
#include "bci_port.h"    /* 开发板适配层 */
#include "bci_signal.h"  /* 第二步：原始数据流 */

#define BCI_PROTO_VERSION 1  /* 协议版本，电脑端会核对 */

enum { S_M1, S_M2, S_TYPE, S_SEQ, S_LEN, S_PAY, S_CRC };  /* 状态：两个帧头、类型、序号、长度、负载、校验 */

/* CRC-16/CCITT-FALSE（初值 0xFFFF，多项式 0x1021） */
static uint16_t crc_update(uint16_t crc, uint8_t b) {
    crc ^= (uint16_t)b << 8;                        /* 新字节放到高位 */
    for (int i = 0; i < 8; i++)                     /* 逐位 */
        crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);  /* 移位并按需异或多项式 */
    return crc;                                     /* 返回 */
}

/* 发送一帧 */
static void send_frame(uint8_t type, uint8_t seq, const uint8_t *pay, uint32_t n) {
    uint8_t head[8] = {'B', 'C', type, seq, (uint8_t)n, (uint8_t)(n >> 8), (uint8_t)(n >> 16), (uint8_t)(n >> 24)};  /* 帧头 */
    uint16_t crc = 0xFFFF;                          /* 校验初值 */
    for (int i = 2; i < 8; i++) crc = crc_update(crc, head[i]);  /* 类型、序号、长度计入校验 */
    for (uint32_t i = 0; i < n; i++) crc = crc_update(crc, pay[i]);  /* 负载计入校验 */
    uint8_t tail[2] = {(uint8_t)crc, (uint8_t)(crc >> 8)};  /* 小端校验 */
    bci_port_write(head, 8);                        /* 发帧头 */
    if (n) bci_port_write(pay, n);                  /* 发负载 */
    bci_port_write(tail, 2);                        /* 发校验 */
}

/* 发送错误帧 */
static void send_error(uint8_t seq, int32_t code, const char *msg) {
    uint8_t buf[96];                                /* 错误码 + 说明 */
    memcpy(buf, &code, 4);                          /* 错误码（小端单片机直接拷贝） */
    int n = (int)strlen(msg); if (n > 90) n = 90;   /* 说明最多 90 字节 */
    memcpy(buf + 4, msg, (size_t)n);                /* 拷贝说明 */
    send_frame(BCI_T_ERROR, seq, buf, (uint32_t)(4 + n));  /* 发送 */
}

/* 回复开发板信息与模型清单（JSON） */
static void handle_hello(bci_proto_t *p) {
    static char js[2048];                           /* JSON 文本 */
    int n = snprintf(js, sizeof js, "{\"proto\":%d,", BCI_PROTO_VERSION);  /* 协议版本 */
    n += bci_port_board_info(js + n, (int)sizeof js - n - 1);  /* 开发板信息 */
    n += snprintf(js + n, sizeof js - n, ",\"payload_cap\":%lu,\"stream\":%d,\"n_models\":%d,\"models\":[",
                  (unsigned long)p->cap, p->stream_ok, bci_n_models);  /* 缓冲区容量、数据流是否可用、模型总数 */
    int i = 0;
    for (; i < bci_n_models && n < (int)sizeof js - 120; i++)  /* 名单放得下多少列多少；完整性由固件身份（含导出清单）保证 */
        n += snprintf(js + n, sizeof js - n, "%s[\"%s\",%d,%d]", i ? "," : "", bci_models[i].name,
                      bci_models[i].kind, bci_models[i].n_inputs);  /* 名称、种类、输入个数 */
    n += snprintf(js + n, sizeof js - n, "],\"models_listed\":%d}", i);  /* 结尾：实际列出的个数 */
    send_frame(BCI_T_HELLO_R, p->seq, (const uint8_t *)js, (uint32_t)n);  /* 发送 */
}

/* 运行一次推理并回复 */
static void handle_infer(bci_proto_t *p) {
    if (p->len < 6) { send_error(p->seq, -10, "infer payload too short"); return; }  /* 负载过短 */
    uint16_t mid; uint32_t nin;                     /* 模型号、输入个数 */
    memcpy(&mid, p->buf, 2); memcpy(&nin, p->buf + 2, 4);  /* 读出 */
    if (mid >= bci_n_models) { send_error(p->seq, -11, "unknown model"); return; }  /* 模型号越界 */
    const bci_model_t *m = &bci_models[mid];        /* 目标模型 */
    if ((int)nin != m->n_inputs || p->len != 6 + 4 * nin) { send_error(p->seq, -12, "input size mismatch"); return; }  /* 尺寸不符 */
    const float *x = (const float *)(p->buf + 8);   /* 输入从第 8 字节起（导出时前面留 2 字节对齐，见电脑端） */
    float out = 0.0f;                               /* 输出 */
    bci_port_marker(0, 1);                          /* 标记推理开始 */
    uint32_t t0 = bci_port_micros();                /* 计时开始 */
    int32_t st = bci_model_run(m, x, p->scratch, &out);  /* 推理 */
    uint32_t us = bci_port_micros() - t0;           /* 耗时 */
    bci_port_marker(0, 0);                          /* 标记推理结束 */
    uint8_t r[12];                                  /* 状态、输出、耗时 */
    memcpy(r, &st, 4); memcpy(r + 4, &out, 4); memcpy(r + 8, &us, 4);  /* 打包 */
    send_frame(BCI_T_INFER_R, p->seq, r, 12);       /* 发送 */
}

/* 第二步：发送一个试次、一个模型的结果（32 字节：编号 u32、模型 u16、接受 u8、状态 i8、输出 f32、
   输入整理 u32、推理 u32、特征 u32、数据齐全→结果就绪 u32、有效电极 u16、有效 fNIRS 通道 u16，单位微秒） */
static void send_result(const bci_result_t *r) {
    uint8_t b[32];                                  /* 打包 */
    memcpy(b, &r->trial_id, 4); memcpy(b + 4, &r->model, 2); b[6] = r->accepted; b[7] = (uint8_t)r->status;
    memcpy(b + 8, &r->value, 4); memcpy(b + 12, &r->prep_us, 4); memcpy(b + 16, &r->infer_us, 4);
    memcpy(b + 20, &r->feat_us, 4); memcpy(b + 24, &r->tail_us, 4); memcpy(b + 28, &r->n_valid_eeg, 2); memcpy(b + 30, &r->n_valid_nirs, 2);
    send_frame(BCI_T_RESULT, 0, b, 32);             /* 序号不用（结果由试次编号对应） */
}

/* 第二步：确认收到数据流帧 */
static void send_ack(bci_proto_t *p, int status) {
    uint8_t b[10];
    uint32_t ne = bci_stream_count(0), nn = bci_stream_count(1);  /* 已收样本数 */
    b[0] = p->type; b[1] = (uint8_t)(int8_t)status;
    memcpy(b + 2, &ne, 4); memcpy(b + 6, &nn, 4);
    send_frame(BCI_T_ACK, p->seq, b, 10);
}

/* 第二步：数据流帧的处理 */
static void handle_stream(bci_proto_t *p) {
    int st = 0;                                     /* 状态 */
    if (!p->stream_ok) { send_error(p->seq, -30, "stream not initialized (memory)"); return; }
    if (p->type == BCI_T_SESSION) {
        if (p->len != 1) { send_error(p->seq, -34, "session payload must be 1 byte (need mask)"); return; }
        st = bci_stream_begin((int)p->buf[0]);      /* 新的一段记录；负载为需要的处理（BCI_NEED_*） */
    } else if (p->type == BCI_T_TRIAL) {
        uint32_t id; double te, tn; uint16_t n, mods[16];
        if (p->len < 22) { send_error(p->seq, -31, "trial payload too short"); return; }
        memcpy(&id, p->buf, 4); memcpy(&te, p->buf + 4, 8); memcpy(&tn, p->buf + 12, 8); memcpy(&n, p->buf + 20, 2);
        if (n > 16 || p->len != 22u + 2u * n) { send_error(p->seq, -32, "trial model list size mismatch"); return; }
        memcpy(mods, p->buf + 22, 2u * n);
        st = bci_stream_trial(id, te, tn, n, mods);  /* 预告试次 */
    } else {                                        /* EEG 或 fNIRS 样本 */
        uint32_t first; uint16_t n;
        if (p->len < 6) { send_error(p->seq, -35, "sample frame too short"); return; }  /* 先核验长度再读帧头（R4） */
        memcpy(&first, p->buf, 4); memcpy(&n, p->buf + 4, 2);
        int nch = (p->type == BCI_T_EEG) ? bci_sig.eeg_nch : bci_sig.nirs_ncol;  /* 每个样本的通道数 */
        if (p->len != 6u + 4u * n * (uint32_t)nch) { send_error(p->seq, -33, "sample frame size mismatch"); return; }
        const float *x = (const float *)(p->buf + 8);  /* 数据从第 8 字节起（与推理帧相同的对齐方式） */
        st = (p->type == BCI_T_EEG) ? bci_stream_eeg(first, n, x) : bci_stream_nirs(first, n, x);  /* 处理（试次齐全时会发出结果帧） */
    }
    send_ack(p, st);                                /* 确认 */
}

/* 第二步：累计统计 */
static void handle_stats(bci_proto_t *p) {
    const bci_stats_t *s = bci_stream_stats();
    uint8_t b[60];
    memcpy(b, &s->eeg_us, 8); memcpy(b + 8, &s->nirs_us, 8); memcpy(b + 16, &s->feat_us, 8); memcpy(b + 24, &s->model_us, 8);
    memcpy(b + 32, &s->eeg_samples, 4); memcpy(b + 36, &s->nirs_samples, 4); memcpy(b + 40, &s->trials, 4); memcpy(b + 44, &s->results, 4);
    memcpy(b + 48, &s->live_bytes, 4); memcpy(b + 52, &s->live_blocks, 4); memcpy(b + 56, &s->peak_bytes, 4);  /* 数据流内存（v3） */
    send_frame(BCI_T_STATS_R, p->seq, b, 60);
}

int bci_proto_init(bci_proto_t *p) {
    int most_in = 0, most_s = 0;                    /* 最大输入与最大临时区 */
    for (int i = 0; i < bci_n_models; i++) {        /* 逐个模型 */
        if (bci_models[i].n_inputs > most_in) most_in = bci_models[i].n_inputs;  /* 输入 */
        int s = bci_model_scratch(&bci_models[i]);  /* 临时区 */
        if (s > most_s) most_s = s;                 /* 取最大 */
    }
    p->state = S_M1;                                /* 等待帧头 */
    p->cap = (uint32_t)(8 + 4 * most_in);           /* 负载容量：模型号 2 + 个数 4 + 对齐 2 + 输入 */
    int nch = bci_sig.eeg_nch > bci_sig.nirs_ncol ? bci_sig.eeg_nch : bci_sig.nirs_ncol;  /* 每个样本的通道数（取两种信号中较多者） */
    uint32_t cap_stream = (uint32_t)(8 + 4 * BCI_STREAM_MAX_SAMPLES * nch);  /* 数据流帧：首样本号 4 + 个数 2 + 对齐 2 + 样本 */
    if (cap_stream > p->cap) p->cap = cap_stream;   /* v3.1：两者取大。v3 只按模型输入计算，单路线 LDA 固件装不下一帧 EEG（-13） */
    p->buf = (uint8_t *)bci_port_alloc(p->cap);     /* 申请负载缓冲区 */
    p->scratch = (float *)bci_port_alloc((size_t)(most_s > 0 ? most_s : 1) * 4);  /* 申请临时区 */
    if (!(p->buf && p->scratch)) return -1;         /* 申请失败时返回错误，由适配层报告 */
    p->stream_ok = (bci_stream_init(p->scratch) == 0);  /* 第二步的会话内存；不够时只禁用数据流，第一步仍可用 */
    bci_stream_on_result(send_result);              /* 结果由协议层发送 */
    return 0;
}

void bci_proto_reset(bci_proto_t *p) {
    p->state = S_M1;                                /* 回到等待帧头 */
}

int bci_proto_busy(const bci_proto_t *p) {
    return p->state != S_M1;                        /* 不在等待帧头，就是正在收一帧 */
}

void bci_proto_feed(bci_proto_t *p, uint8_t c) {
    static uint16_t crc;                            /* 运行中的校验 */
    static int k;                                   /* 多字节字段的计数 */
    switch (p->state) {
    case S_M1: if (c == 'B') p->state = S_M2; break;  /* 第一个帧头 */
    case S_M2: p->state = (c == 'C') ? S_TYPE : (c == 'B' ? S_M2 : S_M1); break;  /* 第二个帧头；不符则重新找 */
    case S_TYPE: p->type = c; crc = crc_update(0xFFFF, c); p->state = S_SEQ; break;  /* 类型 */
    case S_SEQ: p->seq = c; crc = crc_update(crc, c); p->len = 0; k = 0; p->state = S_LEN; break;  /* 序号 */
    case S_LEN:                                     /* 长度，4 字节小端 */
        p->len |= (uint32_t)c << (8 * k); crc = crc_update(crc, c);
        if (++k == 4) {                             /* 长度读完 */
            p->got = 0; k = 0;                      /* 准备读负载 */
            if (p->cap < 2 || p->len > p->cap - 2) { send_error(p->seq, -13, "frame too large"); p->state = S_M1; }  /* 超出容量（先比较、不做可能溢出的加法） */
            else p->state = p->len ? S_PAY : S_CRC; /* 有负载就读负载 */
        }
        break;
    case S_PAY:                                     /* 负载 */
        p->buf[p->got + ((p->type == BCI_T_INFER || p->type == BCI_T_EEG || p->type == BCI_T_NIRS) && p->got >= 6 ? 2 : 0)] = c;  /* 推理帧与样本帧的数据整体后移 2 字节，保证 float 4 字节对齐 */
        crc = crc_update(crc, c);
        if (++p->got == p->len) p->state = S_CRC;   /* 负载读完 */
        break;
    case S_CRC:                                     /* 校验，2 字节小端 */
        if (k == 0) { p->crc_rx = c; k = 1; break; }
        p->crc_rx |= (uint16_t)c << 8; p->state = S_M1;  /* 校验读完，回到等待帧头 */
        if (p->crc_rx != crc) { send_error(p->seq, -14, "crc mismatch"); break; }  /* 校验失败 */
        if (p->type == BCI_T_HELLO) handle_hello(p);       /* 询问 */
        else if (p->type == BCI_T_INFER) handle_infer(p);  /* 推理 */
        else if (p->type >= BCI_T_SESSION && p->type <= BCI_T_NIRS) handle_stream(p);  /* 第二步数据流 */
        else if (p->type == BCI_T_STATS) handle_stats(p);  /* 统计 */
        else send_error(p->seq, -15, "unknown frame type"); /* 未知类型 */
        break;
    }
}
