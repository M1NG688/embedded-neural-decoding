/* 电脑端 C 对照程序（BOARD-CODE-01 R5）：把与开发板完全相同的核心代码（core/bci_stream.c、bci_infer.c 与导出结果）
   编译成电脑程序，读入 tools/host_c_check.py 写好的数据流文件，输出每个试次的中间量与结果，供逐项对照。
   用法：host_harness 输入文件 输出文件 */
#include <stdio.h>       /* 文件读写 */
#include <stdlib.h>      /* malloc */
#include <string.h>      /* memcpy */
#include <time.h>        /* clock */
#include "bci_signal.h"  /* 数据流接口 */
#include "bci_models.h"  /* 模型表、临时区大小 */
#include "bci_port.h"    /* 适配层接口 */

static FILE *g_out;  /* 输出文件 */
static int g_sim = 0;            /* 是否使用模拟时钟（v3：可控时钟时延测试） */
static uint64_t g_now_us = 0;    /* 模拟时钟（微秒），由输入文件的 'K' 记录设定 */
static uint32_t g_port_bytes = 0, g_port_blocks = 0;  /* 适配层看到的当前占用（与数据流自身的统计互相核对） */
extern uint32_t bci_host_count[];  /* 各处理单元的执行计数（core/bci_stream.c） */
#define N_COUNT 10                 /* 计数个数（CN_N） */

/* 适配层：电脑端版本 */
void bci_port_write(const uint8_t *data, size_t n) { (void)data; (void)n; }  /* 不经过协议层，无需发送 */
uint32_t bci_port_micros(void) { return g_sim ? (uint32_t)g_now_us : (uint32_t)((double)clock() * 1e6 / CLOCKS_PER_SEC); }  /* 计时 */
/* 申请与释放：带 8 字节长度头，统计适配层看到的占用 */
void *bci_port_alloc(size_t bytes) {
    uint8_t *p = (uint8_t *)malloc(bytes + 16);
    if (!p) return NULL;
    memcpy(p, &bytes, sizeof bytes); g_port_bytes += (uint32_t)bytes; g_port_blocks++;
    return p + 16;
}
void bci_port_free(void *q) {
    if (!q) return;
    uint8_t *p = (uint8_t *)q - 16; size_t bytes; memcpy(&bytes, p, sizeof bytes);
    g_port_bytes -= (uint32_t)bytes; g_port_blocks--; free(p);
}
int bci_port_board_info(char *buf, int cap) { return snprintf(buf, (size_t)cap, "\"board\":\"host\""); }  /* 板子信息 */
void bci_port_marker(int node, int level) { (void)node; (void)level; }  /* 无标记引脚 */

/* 中间量输出：'X' 试次号 u32、编号 u8、模型号 i32、个数 u32、单精度数值（字节型的有效性转成 0/1） */
void bci_host_trace(uint32_t id, int tag, int model, const void *p, int n, int is_u8) {
    uint8_t t = (uint8_t)tag; int32_t m = model; uint32_t k = (uint32_t)n;
    fputc('X', g_out); fwrite(&id, 4, 1, g_out); fwrite(&t, 1, 1, g_out); fwrite(&m, 4, 1, g_out); fwrite(&k, 4, 1, g_out);
    if (is_u8) {
        for (int i = 0; i < n; i++) { float v = ((const uint8_t *)p)[i] ? 1.0f : 0.0f; fwrite(&v, 4, 1, g_out); }  /* 有效性 */
    } else {
        fwrite(p, 4, (size_t)n, g_out);  /* 数值原样写出 */
    }
}

/* 结果输出：'R' 试次号 u32、模型号 u16、接受 u8、状态 i8、数值 f32、有效电极 u16、有效 fNIRS 通道 u16、
   结果就绪时已收 EEG / fNIRS 样本数 u32×2、模拟时钟 u64 */
static void on_result(const bci_result_t *r) {
    fputc('R', g_out); fwrite(&r->trial_id, 4, 1, g_out); fwrite(&r->model, 2, 1, g_out); fwrite(&r->accepted, 1, 1, g_out);
    fwrite(&r->status, 1, 1, g_out); fwrite(&r->value, 4, 1, g_out); fwrite(&r->n_valid_eeg, 2, 1, g_out); fwrite(&r->n_valid_nirs, 2, 1, g_out);
    uint32_t ne = bci_stream_count(0), nn = bci_stream_count(1);
    fwrite(&ne, 4, 1, g_out); fwrite(&nn, 4, 1, g_out); fwrite(&g_now_us, 8, 1, g_out);
}

/* 快照：'C' 时机 u8（0 段开始前、1 段开始后、2 结束后）、执行计数 u32×10、数据流占用 字节/块/峰值 u32×3、适配层占用 字节/块 u32×2 */
static void snapshot(int when) {
    const bci_stats_t *st = bci_stream_stats();
    fputc('C', g_out); fputc(when, g_out); fwrite(bci_host_count, 4, N_COUNT, g_out);
    fwrite(&st->live_bytes, 4, 1, g_out); fwrite(&st->live_blocks, 4, 1, g_out); fwrite(&st->peak_bytes, 4, 1, g_out);
    fwrite(&g_port_bytes, 4, 1, g_out); fwrite(&g_port_blocks, 4, 1, g_out);
}

/* 调用出错：'F' 记录种类 u8、返回值 i32（交给 Python 判失败） */
static void fail(char kind, int rc) { fputc('F', g_out); fputc(kind, g_out); int32_t v = rc; fwrite(&v, 4, 1, g_out); }

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "用法：host_harness 输入 输出\n"); return 2; }
    FILE *in = fopen(argv[1], "rb"); g_out = fopen(argv[2], "wb");
    if (!in || !g_out) { fprintf(stderr, "无法打开文件\n"); return 2; }
    int most = 1;  /* 各模型临时区的最大值（与协议层相同的申请方式） */
    for (int i = 0; i < bci_n_models; i++) { int s = bci_model_scratch(&bci_models[i]); if (s > most) most = s; }
    if (bci_stream_init((float *)malloc((size_t)most * 4)) != 0) { fprintf(stderr, "数据流内存申请失败\n"); return 3; }
    bci_stream_on_result(on_result);
    int ch;
    float *buf = NULL; size_t cap = 0;  /* 样本缓冲 */
    while ((ch = fgetc(in)) != EOF) {
        if (ch == 'S') {                                  /* 新的一段：处理开关 */
            int need = fgetc(in);
            snapshot(0);                                  /* 段开始前 */
            int rc = bci_stream_begin(need);
            if (rc) fail('S', rc);
            snapshot(1);                                  /* 段开始后 */
        } else if (ch == 'K') {                           /* 模拟时钟：此后送入的数据在这个时刻到达 */
            fread(&g_now_us, 8, 1, in); g_sim = 1;
        } else if (ch == 'T') {                           /* 试次预告 */
            uint32_t id; double te, tn; uint16_t n, mods[64];
            fread(&id, 4, 1, in); fread(&te, 8, 1, in); fread(&tn, 8, 1, in); fread(&n, 2, 1, in);
            if (n > 64) { fprintf(stderr, "模型数过多\n"); return 4; }
            fread(mods, 2, n, in);
            int rc = bci_stream_trial(id, te, tn, n, mods);
            if (rc) fail('T', rc);
        } else if (ch == 'E' || ch == 'N') {              /* EEG 或 fNIRS 样本块 */
            uint32_t first; uint16_t n;
            fread(&first, 4, 1, in); fread(&n, 2, 1, in);
            size_t cnt = (size_t)n * (ch == 'E' ? (size_t)bci_sig.eeg_nch : (size_t)bci_sig.nirs_ncol);
            if (cnt > cap) { cap = cnt; buf = (float *)realloc(buf, cap * 4); }
            if (fread(buf, 4, cnt, in) != cnt) { fprintf(stderr, "输入文件截断\n"); return 4; }
            int rc = ch == 'E' ? bci_stream_eeg(first, n, buf) : bci_stream_nirs(first, n, buf);
            if (rc) fail(ch, rc);
        } else if (ch == 'Q') {
            bci_stream_end();                             /* 释放全部按段申请的缓冲 */
            snapshot(2);                                  /* 结束后 */
            break;
        } else {
            fprintf(stderr, "未知记录 %d\n", ch); return 4;
        }
    }
    fputc('Q', g_out); fclose(g_out); fclose(in);
    return 0;
}
