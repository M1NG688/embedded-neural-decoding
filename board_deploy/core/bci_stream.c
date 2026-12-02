/* 板上信号处理的实现。每条规则在注释里注明对应的离线代码，便于审核逐条对照。
   单精度计算；与离线双精度的差异由电脑端回放工具逐试次比对并报告。 */
#include <math.h>        /* logf、sqrtf、ceil、isfinite */
#include <stdlib.h>      /* NULL */
#include <string.h>      /* memset、memcpy */
#include "bci_signal.h"  /* 接口与参数 */
#include "bci_models.h"  /* 模型 */
#include "bci_port.h"    /* 计时、内存、标记 */

#define MAX_TRIALS 3          /* 同时进行中的试次上限（相邻试次间隔约 25 秒、窗口 15 秒，正常只有 1 个） */
#define MAX_TRIAL_MODELS 16   /* 每个试次最多运行的模型数 */
#define EEG_REF0 (-1000)      /* 200 Hz 参考窗 [-5, -2) 秒：相对任务开始的样本偏移 */
#define EEG_REF1 (-400)
#define EEG_TASK 2000         /* 200 Hz 任务窗 [0, 10) 秒 */
#define DL_REF0 (-500)        /* 100 Hz 参考窗 [-5, -2) 秒 */
#define DL_REF1 (-200)
#define DL_TASK 1000          /* 100 Hz 任务窗 */
#define NIRS_REF0 (-50)       /* 10 Hz 参考窗 [-5, -2) 秒 */
#define NIRS_REF1 (-20)
#define DL_SIGMA_FLOOR 1e-6f  /* 参考窗标准差下限（dlpipe/inputs.py SIGMA_FLOOR） */
#define NIRS_STD_NROW 72      /* fNIRS 网络输入行数 */

/* 电脑端 C 对照（BOARD-CODE-01 R5）：只在电脑端编译时定义 BCI_HOST_TRACE，导出中间量；开发板固件中为空操作 */
#ifdef BCI_HOST_TRACE
void bci_host_trace(uint32_t id, int tag, int model, const void *p, int n, int is_u8);  /* 由 tests/host/host_harness.c 提供 */
#define TRACE(id, tag, model, p, n, u8) bci_host_trace(id, tag, model, p, n, u8)
#else
#define TRACE(id, tag, model, p, n, u8) ((void)0)
#endif
enum { TR_VALID_E = 1, TR_VALID_DL, TR_VALID_N, TR_E1, TR_N1, TR_N3, TR_NET_EEG, TR_NET_NIRS, TR_XIN };  /* 中间量编号 */
/* 电脑端 C 对照：各处理单元的执行计数（v3：核查无关运算不只看 trace 是否缺席）；开发板固件中为空操作 */
enum { CN_EEG_FRONT, CN_BAND, CN_DLWIN, CN_E1, CN_NET_EEG, CN_NIRS_FRONT, CN_N1, CN_N3, CN_NET_NIRS, CN_INFER, CN_N };
#ifdef BCI_HOST_TRACE
uint32_t bci_host_count[CN_N];  /* 由对照程序读取 */
#define COUNT(k) (bci_host_count[k]++)
#else
#define COUNT(k) ((void)0)
#endif

/* 标记引脚的节点号（与适配层约定） */
enum { NODE_MODEL = 0, NODE_EEG = 1, NODE_NIRS = 2, NODE_FEAT = 3 };

/* 一个进行中的试次 */
typedef struct {
    int used;                                  /* 是否占用 */
    uint32_t id;                               /* 试次编号 */
    int nmod;                                  /* 模型数 */
    uint16_t mods[MAX_TRIAL_MODELS];           /* 模型号 */
    int32_t n0, nd, m0;                        /* 200 Hz、100 Hz、10 Hz 的任务开始样本 */
    uint32_t e_stop, m_stop;                   /* 完成所需的 EEG、fNIRS 样本数 */
    float *e1ref, *e1task;                     /* 各电极 × 各频带的平方和：参考窗、任务窗 */
    float *rmin, *rmax;                        /* 头皮电极原始值的最小、最大：[窗口 0 参考 / 1 任务][电极] */
    float *dlref, *dltask;                     /* 100 Hz 基础滤波信号：电极 × 300、电极 × 1000 */
    float *nref, *ntask;                       /* 低通后浓度：72 行 × 30、72 行 × 100 */
    float *nmin, *nmax;                        /* 光强原始值的最小、最大：[窗口][72 列] */
} trial_t;

/* 会话状态 */
static struct {
    int ready;                   /* 内存已申请 */
    int need;                    /* 本段需要的处理（BCI_NEED_*）；0 表示尚未开始一段记录 */
    uint32_t ne, nn;             /* 已收 EEG、fNIRS 样本数 */
    int eeg_z, band_z, nirs_z;   /* 各串联滤波每个通道的状态个数 */
    float *ze, *zb, *zn;         /* 滤波状态：基础（电极）、频带（电极 × 频带）、低通（72 行） */
    uint8_t *ie, *ib, *in_;      /* 各级是否已用首个输入初始化 */
    float *held;                 /* 每个电极失效前最后一个有效值 */
    uint32_t *e_bad;             /* 每个电极第一次出现非有限值的样本（没有为 UINT32_MAX） */
    uint32_t *n_bad;             /* 每个物理通道第一次出现非正或非有限光强的样本 */
    double *i0sum;               /* 前 nirs_start 个样本的光强和（I0） */
    float *base, *band;          /* 当前样本的基础滤波输出（电极）、频带输出（电极 × 频带） */
    float *conc;                 /* 当前样本的低通后浓度（72 行） */
    trial_t tr[MAX_TRIALS];      /* 进行中的试次 */
    float *feat_e1, *feat_n1, *feat_n3;   /* 特征 */
    float *net_eeg, *net_nirs;   /* 网络输入（fNIRS 为标准化前） */
    uint8_t *valid_e, *valid_dl, *valid_n;  /* 有效性：头皮电极、DL 头皮电极、物理通道 */
    float *xin;                  /* 模型输入组装区 */
    float *scratch;              /* 模型临时区（与协议层共用） */
    bci_stats_t st;              /* 累计统计 */
    void (*cb)(const bci_result_t *r);  /* 结果回调 */
} S;

#define CFG bci_sig  /* 参数 */

/* ---------------------------------------------------------------- 滤波 */
static int cascade_nz(const bci_cascade_t *c) {
    int n = 0;                                            /* 状态个数 */
    for (int s = 0; s < c->nst; s++) n += 2 * c->st[s].nsec;  /* 每节 2 个 */
    return n;
}

/* 一个样本经过若干级串联。每级第一次运行时，状态 = zi × 本级第一个输入（mlpipe/filters.py run_cascade）。
   二阶节为直接 II 型转置，与 scipy.signal.sosfilt 相同。 */
static float cascade_step(const bci_cascade_t *c, float *z, uint8_t *init, float x) {
    for (int s = 0; s < c->nst; s++) {                    /* 逐级 */
        const bci_stage_t *st = &c->st[s];                /* 本级 */
        if (!init[s]) {                                   /* 本级第一个输入 */
            for (int i = 0; i < 2 * st->nsec; i++) z[i] = st->zi[i] * x;  /* 稳态初始化 */
            init[s] = 1;
        }
        for (int k = 0; k < st->nsec; k++) {              /* 逐节 */
            const float *q = st->sos + 6 * k;             /* b0 b1 b2 a0 a1 a2（a0 = 1） */
            float *zz = z + 2 * k;                        /* 本节状态 */
            float y = q[0] * x + zz[0];                   /* 输出 */
            zz[0] = q[1] * x - q[4] * y + zz[1];          /* 更新状态 1 */
            zz[1] = q[2] * x - q[5] * y;                  /* 更新状态 2 */
            x = y;                                        /* 送入下一节 */
        }
        z += 2 * st->nsec;                                /* 下一级的状态 */
    }
    return x;                                             /* 串联输出 */
}

/* ---------------------------------------------------------------- 内存 */
#define HDR 16  /* 长度头（保持 16 字节对齐） */
static void *zalloc(size_t bytes) {
    uint8_t *p = (uint8_t *)bci_port_alloc(bytes + HDR);  /* 多申请一个长度头 */
    if (!p) return NULL;
    memcpy(p, &bytes, sizeof bytes);                      /* 记下长度，释放时扣减统计 */
    memset(p + HDR, 0, bytes);                            /* 清零 */
    S.st.live_bytes += (uint32_t)bytes; S.st.live_blocks++;  /* 当前占用 */
    if (S.st.live_bytes > S.st.peak_bytes) S.st.peak_bytes = S.st.live_bytes;  /* 峰值 */
    return p + HDR;
}

static void zfree(void *q) {
    if (!q) return;
    uint8_t *p = (uint8_t *)q - HDR;
    size_t bytes;
    memcpy(&bytes, p, sizeof bytes);                      /* 取回长度 */
    S.st.live_bytes -= (uint32_t)bytes; S.st.live_blocks--;
    bci_port_free(p);                                     /* 释放 */
}

#define ZFREE(x) do { zfree(x); (x) = NULL; } while (0)  /* 释放并置空 */

int bci_stream_init(float *model_scratch) {
    int NB = CFG.n_bands;
    S.eeg_z = cascade_nz(&CFG.eeg_base);                  /* 基础滤波状态数 */
    S.band_z = 0;
    for (int b = 0; b < NB; b++) { int z = cascade_nz(&CFG.eeg_band[b]); if (z > S.band_z) S.band_z = z; }  /* 各频带取最大，等长存放 */
    S.nirs_z = cascade_nz(&CFG.nirs_lp);                  /* 低通状态数 */
    int most = 0;                                         /* 模型输入的最大个数（按本固件实际包含的模型） */
    for (int i = 0; i < bci_n_models; i++) if (bci_models[i].n_inputs > most) most = bci_models[i].n_inputs;
    S.xin = zalloc(sizeof(float) * (most > 0 ? most : 1)); /* 框架常驻：模型输入组装区 */
    S.scratch = model_scratch;                            /* 与协议层共用 */
    S.ready = S.xin != NULL;                              /* 滤波状态、特征与网络输入区按段在 begin 中申请（v3：内存口径） */
    S.need = 0;                                           /* 等电脑端开始一段记录 */
    return S.ready ? 0 : -1;
}

/* 一个模型（含子模型）需要的处理 */
static int model_need(const bci_model_t *m) {
    if (m->kind == BCI_KIND_NET_DEC) return model_need(m->sub[0]) | model_need(m->sub[1]);  /* 两个子模型的并集 */
    int r = 0;
    for (int q = 0; q < 2; q++)                           /* 各输入种类 */
        switch (m->in_code[q]) {
        case BCI_IN_E1: r |= BCI_NEED_E1; break;
        case BCI_IN_EEG_NET: r |= BCI_NEED_EEGNET; break;
        case BCI_IN_N1: r |= BCI_NEED_N1; break;
        case BCI_IN_N3: r |= BCI_NEED_N3; break;
        case BCI_IN_NIRS_NET: r |= BCI_NEED_NIRSNET; break;
        default: break;
        }
    return r;
}

#define NEED_EEG(n) ((n) & (BCI_NEED_E1 | BCI_NEED_EEGNET))  /* 是否需要 EEG */

void bci_stream_on_result(void (*cb)(const bci_result_t *r)) { S.cb = cb; }  /* 设置回调 */
const bci_stats_t *bci_stream_stats(void) { return &S.st; }                    /* 统计 */
uint32_t bci_stream_count(int modality) { return modality == 0 ? S.ne : S.nn; } /* 已收样本数 */

static void trial_free(trial_t *t) {
    float **bufs[] = {&t->e1ref, &t->e1task, &t->rmin, &t->rmax, &t->dlref, &t->dltask, &t->nref, &t->ntask, &t->nmin, &t->nmax};
    for (unsigned i = 0; i < sizeof bufs / sizeof bufs[0]; i++) ZFREE(*bufs[i]);  /* 释放 */
    t->used = 0;
}

/* 释放全部按段申请的缓冲（滤波状态、特征、网络输入、进行中的试次） */
static void session_free(void) {
    for (int i = 0; i < MAX_TRIALS; i++) if (S.tr[i].used) trial_free(&S.tr[i]);  /* 丢弃未完成的试次 */
    void **bufs[] = {(void **)&S.ze, (void **)&S.ie, (void **)&S.held, (void **)&S.e_bad, (void **)&S.base, (void **)&S.valid_e,
                     (void **)&S.valid_dl, (void **)&S.zb, (void **)&S.ib, (void **)&S.band, (void **)&S.feat_e1, (void **)&S.net_eeg,
                     (void **)&S.zn, (void **)&S.in_, (void **)&S.n_bad, (void **)&S.i0sum, (void **)&S.conc, (void **)&S.valid_n,
                     (void **)&S.feat_n1, (void **)&S.feat_n3, (void **)&S.net_nirs};
    for (unsigned i = 0; i < sizeof bufs / sizeof bufs[0]; i++) ZFREE(*bufs[i]);
    S.need = 0;
}

void bci_stream_end(void) { session_free(); }

int bci_stream_begin(int need) {
    int B = CFG.n_brain, NB = CFG.n_bands, NC = CFG.nirs_ncol, NP = CFG.n_phys;
    if (!S.ready) return -1;                              /* 未初始化 */
    if (need <= 0 || need > BCI_NEED_ALL) return -2;      /* 开关不合法 */
    session_free();                                       /* 上一段的缓冲全部释放，A→B→A 不残留历史状态（v3） */
    int ok = 1;                                           /* 只申请本段需要的部分：报告的占用即"框架常驻 + 本段增量" */
    if (NEED_EEG(need)) {                                 /* EEG 共同前端：基础滤波、失效锁存、有效性 */
        S.ze = zalloc(sizeof(float) * B * S.eeg_z); S.ie = zalloc((size_t)B * CFG.eeg_base.nst);
        S.held = zalloc(sizeof(float) * B); S.e_bad = zalloc(sizeof(uint32_t) * B); S.base = zalloc(sizeof(float) * B);
        S.valid_e = zalloc(B);
        ok &= S.ze && S.ie && S.held && S.e_bad && S.base && S.valid_e;
    }
    if (need & BCI_NEED_E1) {                             /* 频带滤波与 E1 */
        S.zb = zalloc(sizeof(float) * B * NB * S.band_z); S.ib = zalloc((size_t)B * NB * 4);
        S.band = zalloc(sizeof(float) * B * NB); S.feat_e1 = zalloc(sizeof(float) * B * NB);
        ok &= S.zb && S.ib && S.band && S.feat_e1;
    }
    if (need & BCI_NEED_EEGNET) { S.valid_dl = zalloc(B); S.net_eeg = zalloc(sizeof(float) * B * DL_TASK); ok &= S.valid_dl && S.net_eeg; }  /* EEG 网络输入 */
    if (need & BCI_NEED_NIRS) {                           /* fNIRS 共同前端：浓度、低通、失效锁存、有效性 */
        S.zn = zalloc(sizeof(float) * NC * S.nirs_z); S.in_ = zalloc((size_t)NC * CFG.nirs_lp.nst);
        S.n_bad = zalloc(sizeof(uint32_t) * NP); S.i0sum = zalloc(sizeof(double) * NC); S.conc = zalloc(sizeof(float) * NC);
        S.valid_n = zalloc(NP);
        ok &= S.zn && S.in_ && S.n_bad && S.i0sum && S.conc && S.valid_n;
    }
    if (need & BCI_NEED_N1) { S.feat_n1 = zalloc(sizeof(float) * NC * 2); ok &= S.feat_n1 != NULL; }   /* N1 */
    if (need & BCI_NEED_N3) { S.feat_n3 = zalloc(sizeof(float) * NC * 2); ok &= S.feat_n3 != NULL; }   /* N3 */
    if (need & BCI_NEED_NIRSNET) { S.net_nirs = zalloc(sizeof(float) * NC * CFG.nirs_task); ok &= S.net_nirs != NULL; }  /* fNIRS 网络输入 */
    if (!ok) { session_free(); return -3; }               /* 内存不足 */
    S.need = need;                                        /* 本段需要的处理 */
    S.ne = S.nn = 0;                                      /* 样本计数清零 */
    if (S.e_bad) for (int c = 0; c < B; c++) S.e_bad[c] = UINT32_MAX;  /* 尚未失效（其余缓冲申请时已清零） */
    if (S.n_bad) for (int q = 0; q < NP; q++) S.n_bad[q] = UINT32_MAX;
    return 0;
}

/* ---------------------------------------------------------------- 试次 */
static int onset_index(double t_ms, int fs) {
    return (int)ceil(t_ms * fs / 1000.0 - 1e-9);          /* ⌈t×fs/1000 − 1e−9⌉（mlpipe/eeg.py onset_index、dlpipe/inputs.py onset_100） */
}

int bci_stream_trial(uint32_t id, double eeg_onset_ms, double nirs_onset_ms, int n_models, const uint16_t *models) {
    if (!S.ready || !S.need) return -1;                   /* 未初始化或尚未开始一段记录 */
    if (n_models < 1 || n_models > MAX_TRIAL_MODELS) return -2;  /* 模型数不对 */
    for (int i = 0; i < n_models; i++) {
        if (models[i] >= bci_n_models) return -3;         /* 模型号越界 */
        if (model_need(&bci_models[models[i]]) & ~S.need) return -8;  /* 模型需要的处理在本段被关闭 */
    }
    if (!(eeg_onset_ms >= 0.0 && eeg_onset_ms < 1e9 && nirs_onset_ms >= 0.0 && nirs_onset_ms < 1e9)) return -10;  /* 时刻须有限、非负、可表示 */
    for (int i = 0; i < MAX_TRIALS; i++) if (S.tr[i].used && S.tr[i].id == id) return -9;  /* 试次编号重复 */
    trial_t *t = NULL;                                    /* 找空位 */
    for (int i = 0; i < MAX_TRIALS; i++) if (!S.tr[i].used) { t = &S.tr[i]; break; }
    if (!t) return -4;                                    /* 同时进行的试次太多 */
    int32_t n0 = onset_index(eeg_onset_ms, CFG.eeg_fs), nd = onset_index(eeg_onset_ms, CFG.eeg_fs / 2);  /* 200 Hz 与 100 Hz */
    int32_t m0 = onset_index(nirs_onset_ms, CFG.nirs_fs); /* 10 Hz */
    int32_t e_first = n0 + EEG_REF0;                      /* EEG 最早需要的样本（200 Hz 参考窗起点） */
    if (2 * (nd + DL_REF0) < e_first) e_first = 2 * (nd + DL_REF0);  /* 100 Hz 参考窗起点对应的 200 Hz 样本 */
    if (NEED_EEG(S.need) && n0 + EEG_REF0 < 2) return -5;                           /* 窗口越界（离线同样报错） */
    if ((S.need & BCI_NEED_NIRS) && m0 + NIRS_REF0 < CFG.nirs_start) return -5;
    if (NEED_EEG(S.need) && (e_first < 0 || (uint32_t)e_first < S.ne)) return -6;   /* 预告太晚：参考窗已经开始 */
    if ((S.need & BCI_NEED_NIRS) && (uint32_t)(m0 + NIRS_REF0) < S.nn) return -6;
    int B = CFG.n_brain, NB = CFG.n_bands, NC = CFG.nirs_ncol;
    memset(t, 0, sizeof *t);                              /* 清空 */
    int ok = 1;                                           /* 只申请本段需要的缓冲（单路线测量时内存即该路线实际所需） */
    if (S.need & BCI_NEED_E1) { t->e1ref = zalloc(sizeof(float) * B * NB); t->e1task = zalloc(sizeof(float) * B * NB); ok &= t->e1ref && t->e1task; }
    if (NEED_EEG(S.need)) { t->rmin = zalloc(sizeof(float) * 2 * B); t->rmax = zalloc(sizeof(float) * 2 * B); ok &= t->rmin && t->rmax; }
    if (S.need & BCI_NEED_EEGNET) { t->dlref = zalloc(sizeof(float) * B * (DL_REF1 - DL_REF0)); t->dltask = zalloc(sizeof(float) * B * DL_TASK); ok &= t->dlref && t->dltask; }
    if (S.need & BCI_NEED_NIRS) {
        t->nref = zalloc(sizeof(float) * NC * (NIRS_REF1 - NIRS_REF0)); t->ntask = zalloc(sizeof(float) * NC * CFG.nirs_task);
        t->nmin = zalloc(sizeof(float) * 2 * NC); t->nmax = zalloc(sizeof(float) * 2 * NC);
        ok &= t->nref && t->ntask && t->nmin && t->nmax;
    }
    if (!ok) { trial_free(t); return -7; }                /* 内存不足 */
    if (t->rmin) for (int i = 0; i < 2 * B; i++) { t->rmin[i] = INFINITY; t->rmax[i] = -INFINITY; }    /* 最小、最大初值 */
    if (t->nmin) for (int i = 0; i < 2 * NC; i++) { t->nmin[i] = INFINITY; t->nmax[i] = -INFINITY; }
    t->used = 1; t->id = id; t->nmod = n_models;          /* 登记 */
    memcpy(t->mods, models, sizeof(uint16_t) * (size_t)n_models);
    t->n0 = n0; t->nd = nd; t->m0 = m0;
    t->e_stop = 0;                                        /* 完成所需的 EEG 样本数：按本段打开的处理取最大（v3） */
    if (S.need & BCI_NEED_E1) t->e_stop = (uint32_t)(n0 + EEG_TASK);  /* 200 Hz 任务窗结束 */
    if ((S.need & BCI_NEED_EEGNET) && (uint32_t)(2 * (nd + DL_TASK)) > t->e_stop) t->e_stop = (uint32_t)(2 * (nd + DL_TASK));  /* 100 Hz 任务窗结束对应的 200 Hz 样本（dlpipe stop200） */
    t->m_stop = (uint32_t)(m0 + CFG.nirs_task);           /* fNIRS 任务窗结束 */
    if (!NEED_EEG(S.need)) t->e_stop = 0;                 /* 不用 EEG：不等 EEG 数据 */
    if (!(S.need & BCI_NEED_NIRS)) t->m_stop = 0;         /* 不用 fNIRS：不等 fNIRS 数据 */
    return 0;
}

/* 试次完成：算特征、判断有效性与接受条件、运行模型、回调结果。只计算本段打开的处理（BOARD-CODE-01 R1）。 */
static void trial_finish(trial_t *t) {
    const int B = CFG.n_brain, NB = CFG.n_bands, NC = CFG.nirs_ncol, NP = CFG.n_phys, NT = CFG.nirs_task;
    uint32_t t_ready = bci_port_micros();                 /* 所需样本已全部到达 */
    bci_port_marker(NODE_FEAT, 1);                        /* 标记：特征计算开始 */
    int nve = 0, nvn = 0;                                 /* 有效电极数、有效物理通道数（关闭的模态记 0） */
    if (NEED_EEG(S.need)) {
        /* 头皮电极有效性：任务窗结束前没有失效，且参考窗、任务窗内原始值不全相同（mlpipe/eeg.py eeg_trial valid） */
        for (int c = 0; c < B; c++) {
            int flat = (t->rmin[c] == t->rmax[c]) || (t->rmin[B + c] == t->rmax[B + c]);  /* 平线 */
            S.valid_e[c] = (S.e_bad[c] >= (uint32_t)(t->n0 + EEG_TASK)) && !flat;
            if (S.valid_dl) S.valid_dl[c] = S.valid_e[c] && (S.e_bad[c] >= (uint32_t)(2 * (t->nd + DL_TASK)));  /* DL 另要求 100 Hz 窗口内未失效（只在打开网络输入时） */
            nve += S.valid_e[c];                          /* 接受条件沿用第一阶段的有效电极数 */
        }
    }
    if (S.need & BCI_NEED_E1) {
        COUNT(CN_E1);
        /* E1：ln(max(P_task, eps) / max(P_ref, eps))，P 为窗口内平方的平均；无效电极记 NaN（电极优先、频带在后） */
        for (int c = 0; c < B; c++)
            for (int b = 0; b < NB; b++) {
                float pt = t->e1task[c * NB + b] / (float)EEG_TASK, pr = t->e1ref[c * NB + b] / (float)(EEG_REF1 - EEG_REF0);  /* 平均功率 */
                S.feat_e1[c * NB + b] = S.valid_e[c] ? logf(fmaxf(pt, CFG.e1_eps) / fmaxf(pr, CFG.e1_eps)) : NAN;
            }
    }
    if (S.need & BCI_NEED_EEGNET) {
        COUNT(CN_NET_EEG);
        /* EEG 网络输入：任务窗 / 参考窗总体标准差（下限 1e−6），无效电极置 0（dlpipe/inputs.py baseline_correct） */
        const int LR = DL_REF1 - DL_REF0;
        for (int c = 0; c < B; c++) {
            float *o = S.net_eeg + c * DL_TASK;           /* 输出行 */
            if (!S.valid_dl[c]) { memset(o, 0, sizeof(float) * DL_TASK); continue; }
            const float *r = t->dlref + c * LR;           /* 参考窗 */
            float m = 0.0f, v = 0.0f;
            for (int i = 0; i < LR; i++) m += r[i];
            m /= (float)LR;                               /* 均值 */
            for (int i = 0; i < LR; i++) v += (r[i] - m) * (r[i] - m);
            float sd = sqrtf(v / (float)LR);              /* 总体标准差 */
            float inv = 1.0f / fmaxf(sd, DL_SIGMA_FLOOR); /* 除以标准差 */
            for (int i = 0; i < DL_TASK; i++) o[i] = t->dltask[c * DL_TASK + i] * inv;
        }
    }
    if (S.need & BCI_NEED_NIRS) {
        /* fNIRS 物理通道有效性：任务窗结束前未锁存，且两个波长在参考窗、任务窗内都不是平线（mlpipe/nirs.py nirs_trial valid） */
        for (int p = 0; p < NP; p++) {
            int flat = 0;
            for (int w = 0; w < 2; w++) {                 /* 两个波长列 */
                int col = p + w * NP;
                flat |= (t->nmin[col] == t->nmax[col]) || (t->nmin[NC + col] == t->nmax[NC + col]);
            }
            S.valid_n[p] = (S.n_bad[p] >= t->m_stop) && !flat;
            nvn += S.valid_n[p];
        }
        /* N1（均值、斜率）、N3（模板系数、均值）与 fNIRS 网络输入：y = 任务窗 − 参考窗均值；只算本段打开的输出（v3） */
        const int do_n1 = S.need & BCI_NEED_N1, do_n3 = S.need & BCI_NEED_N3, do_net = S.need & BCI_NEED_NIRSNET;
        if (do_n1) COUNT(CN_N1);
        if (do_n3) COUNT(CN_N3);
        if (do_net) COUNT(CN_NET_NIRS);
        const int LN = NIRS_REF1 - NIRS_REF0;
        for (int r = 0; r < NC; r++) {
            int p = r % NP;                               /* 前 36 行 HbO、后 36 行 HbR，共用物理通道 */
            float *y = do_net ? S.net_nirs + r * NT : NULL;  /* 网络输入（标准化前） */
            if (!S.valid_n[p]) {                          /* 无效：特征记 NaN，网络输入置 0 */
                if (do_n1) S.feat_n1[2 * r] = S.feat_n1[2 * r + 1] = NAN;
                if (do_n3) S.feat_n3[2 * r] = S.feat_n3[2 * r + 1] = NAN;
                if (y) memset(y, 0, sizeof(float) * NT);
                continue;
            }
            float base = 0.0f;
            for (int i = 0; i < LN; i++) base += t->nref[r * LN + i];
            base /= (float)LN;                            /* 参考窗均值 */
            float mean = 0.0f, sl = 0.0f, be = 0.0f;
            for (int i = 0; i < NT; i++) {
                float yi = t->ntask[r * NT + i] - base;   /* 减参考窗均值 */
                if (y) y[i] = yi;
                if (do_n1 | do_n3) mean += yi;            /* 均值（N1、N3 共用） */
                if (do_n1) sl += CFG.tc[i] * yi;          /* 斜率的累加（tc 已去均值） */
                if (do_n3) be += CFG.qc[i] * yi;          /* 模板系数的累加（qc 已去均值） */
            }
            mean /= (float)NT;
            if (do_n1) { S.feat_n1[2 * r] = mean; S.feat_n1[2 * r + 1] = sl / CFG.tc_ss; }   /* N1 */
            if (do_n3) { S.feat_n3[2 * r] = be / CFG.qc_ss; S.feat_n3[2 * r + 1] = mean; }   /* N3 */
        }
    }
    uint32_t feat_us = bci_port_micros() - t_ready;       /* 特征耗时 */
    if (NEED_EEG(S.need)) TRACE(t->id, TR_VALID_E, -1, S.valid_e, B, 1);  /* 电脑端对照 */
    if (S.need & BCI_NEED_EEGNET) TRACE(t->id, TR_VALID_DL, -1, S.valid_dl, B, 1);
    if (S.need & BCI_NEED_E1) TRACE(t->id, TR_E1, -1, S.feat_e1, B * NB, 0);
    if (S.need & BCI_NEED_EEGNET) TRACE(t->id, TR_NET_EEG, -1, S.net_eeg, B * DL_TASK, 0);
    if (S.need & BCI_NEED_NIRS) TRACE(t->id, TR_VALID_N, -1, S.valid_n, NP, 1);
    if (S.need & BCI_NEED_N1) TRACE(t->id, TR_N1, -1, S.feat_n1, NC * 2, 0);
    if (S.need & BCI_NEED_N3) TRACE(t->id, TR_N3, -1, S.feat_n3, NC * 2, 0);
    if (S.need & BCI_NEED_NIRSNET) TRACE(t->id, TR_NET_NIRS, -1, S.net_nirs, NC * NT, 0);
    bci_port_marker(NODE_FEAT, 0);
    S.st.feat_us += feat_us;
    int ok_e = nve >= CFG.min_eeg, ok_n = nvn >= CFG.min_nirs;  /* 接受条件（mlpipe/evaluate.py accept_mask） */
    for (int k = 0; k < t->nmod; k++) {                   /* 逐个模型 */
        const bci_model_t *m = &bci_models[t->mods[k]];
        bci_result_t res;
        memset(&res, 0, sizeof res);
        res.trial_id = t->id; res.model = t->mods[k]; res.feat_us = feat_us;
        res.n_valid_eeg = (uint16_t)nve; res.n_valid_nirs = (uint16_t)nvn;
        res.accepted = (uint8_t)((m->need & 1 ? ok_e : 1) && (m->need & 2 ? ok_n : 1));
        if (res.accepted) {
            bci_port_marker(NODE_MODEL, 1);               /* 标记：本模型开始（输入整理 + 推理，R3：不留未标记的空档） */
            uint32_t t0 = bci_port_micros();
            /* 组装输入：决策融合时按子模型（或各头）依次拼接 */
            int off = 0;
            const bci_model_t *parts[2] = {m, NULL};
            int nparts = 1, codes[2] = {m->in_code[0], m->in_code[1]};
            if (m->kind == BCI_KIND_NET_DEC) { parts[0] = m->sub[0]; parts[1] = m->sub[1]; nparts = 2; codes[0] = m->sub[0]->in_code[0]; codes[1] = m->sub[1]->in_code[0]; }
            else if (m->in_code[1] != 0) nparts = 2;     /* 决策融合的两个头，或特征融合的两路输入（EEG 在前） */
            for (int q = 0; q < nparts && res.status == 0; q++) {
                const bci_model_t *pm = parts[q] ? parts[q] : m;
                switch (codes[q]) {
                case BCI_IN_E1: memcpy(S.xin + off, S.feat_e1, sizeof(float) * B * NB); off += B * NB; break;
                case BCI_IN_N1: memcpy(S.xin + off, S.feat_n1, sizeof(float) * NC * 2); off += NC * 2; break;
                case BCI_IN_N3: memcpy(S.xin + off, S.feat_n3, sizeof(float) * NC * 2); off += NC * 2; break;
                case BCI_IN_EEG_NET: memcpy(S.xin + off, S.net_eeg, sizeof(float) * B * DL_TASK); off += B * DL_TASK; break;
                case BCI_IN_NIRS_NET:                     /* 按该模型训练部分的统计量逐行标准化；无效行与训练中无有效值的行置 0（dlpipe/standardize.py） */
                    for (int r = 0; r < NC; r++) {
                        float *o = S.xin + off + r * NT;
                        if (!S.valid_n[r % NP] || pm->std_off[r]) { memset(o, 0, sizeof(float) * NT); continue; }
                        float mu = pm->std_mean[r], is = 1.0f / pm->std_scale[r];
                        for (int i = 0; i < NT; i++) o[i] = (S.net_nirs[r * NT + i] - mu) * is;
                    }
                    off += NC * NT; break;
                default: res.status = -8;                 /* 未知输入种类 */
                }
            }
            if (res.status == 0 && off != m->n_inputs) res.status = -9;  /* 尺寸不符 */
            if (res.status == 0) TRACE(t->id, TR_XIN, t->mods[k], S.xin, off, 0);  /* 电脑端对照：模型输入 */
            uint32_t t1 = bci_port_micros();
            res.prep_us = t1 - t0;                        /* 输入整理 */
            if (res.status == 0) {
                COUNT(CN_INFER);
                res.status = (int8_t)bci_model_run(m, S.xin, S.scratch, &res.value);  /* 推理 */
                res.infer_us = bci_port_micros() - t1;
            }
            bci_port_marker(NODE_MODEL, 0);
            S.st.model_us += res.prep_us + res.infer_us;
        }
        res.tail_us = bci_port_micros() - t_ready;        /* 数据齐全 → 本结果就绪（含此前各模型与结果发送） */
        S.st.results++;
        if (S.cb) S.cb(&res);                             /* 交给协议层发送 */
    }
    S.st.trials++;
    trial_free(t);                                        /* 释放 */
}

/* 检查所有进行中的试次是否已经齐全 */
static void check_done(void) {
    for (int i = 0; i < MAX_TRIALS; i++) {
        trial_t *t = &S.tr[i];
        if (t->used && S.ne >= t->e_stop && S.nn >= t->m_stop) trial_finish(t);
    }
}

/* ---------------------------------------------------------------- 数据流 */
int bci_stream_eeg(uint32_t first, int n, const float *x) {
    if (!S.ready) return -1;
    if (!NEED_EEG(S.need)) return -22;                    /* 本段不需要 EEG：不应收到 EEG 数据 */
    if (first != S.ne || n < 0 || S.ne + (uint32_t)n < S.ne) return -20;  /* 样本不连续（丢帧）或计数溢出 */
    const int do_e1 = S.need & BCI_NEED_E1, do_dl = S.need & BCI_NEED_EEGNET;  /* 频带与 E1、100 Hz 网络窗口 */
    const int B = CFG.n_brain, NB = CFG.n_bands, NCH = CFG.eeg_nch, LR = DL_REF1 - DL_REF0;
    for (int k = 0; k < n; k++) {
        const float *row = x + k * NCH;                   /* 本样本的全部通道 */
        uint32_t idx = S.ne;                              /* 本样本序号 */
        bci_port_marker(NODE_EEG, 1);
        uint32_t t0 = bci_port_micros();
        COUNT(CN_EEG_FRONT);
        if (do_e1) COUNT(CN_BAND);
        if (do_dl) COUNT(CN_DLWIN);
        for (int c = 0; c < B; c++) {                     /* 只处理头皮电极；眼电不参与这 6 条路线 */
            float v = row[CFG.brain_idx[c]];              /* 原始值 */
            if (S.e_bad[c] == UINT32_MAX && !isfinite(v)) S.e_bad[c] = idx;  /* 第一次出现非有限值：锁存 */
            if (S.e_bad[c] != UINT32_MAX) v = S.held[c];  /* 失效后保持失效前最后一个值（mlpipe/eeg.py preprocess_eeg） */
            else S.held[c] = v;                           /* 记下最后一个有效值 */
            float b = cascade_step(&CFG.eeg_base, S.ze + c * S.eeg_z, S.ie + c * CFG.eeg_base.nst, v);  /* 基础滤波 */
            S.base[c] = b;
            if (do_e1) for (int q = 0; q < NB; q++)       /* 各频带（只有 E1 需要） */
                S.band[c * NB + q] = cascade_step(&CFG.eeg_band[q], S.zb + (c * NB + q) * S.band_z, S.ib + (c * NB + q) * 4, b);
        }
        uint32_t dt = bci_port_micros() - t0;
        S.st.eeg_us += dt;
        bci_port_marker(NODE_EEG, 0);
        bci_port_marker(NODE_FEAT, 1);                    /* 窗口累积计入特征节点 */
        t0 = bci_port_micros();
        for (int i = 0; i < MAX_TRIALS; i++) {            /* 累积到进行中的试次 */
            trial_t *t = &S.tr[i];
            if (!t->used) continue;
            int32_t rel = (int32_t)idx - t->n0;           /* 相对 200 Hz 任务开始 */
            int w = (rel >= EEG_REF0 && rel < EEG_REF1) ? 0 : (rel >= 0 && rel < EEG_TASK) ? 1 : -1;  /* 参考窗或任务窗 */
            if (w >= 0) {
                float *acc = w ? t->e1task : t->e1ref;        /* 未打开 E1 时为 NULL，下面不会使用 */
                for (int c = 0; c < B; c++) {
                    float raw = row[CFG.brain_idx[c]];    /* 原始值（平线检查用原始数据） */
                    if (raw < t->rmin[w * B + c]) t->rmin[w * B + c] = raw;
                    if (raw > t->rmax[w * B + c]) t->rmax[w * B + c] = raw;
                    if (do_e1) for (int q = 0; q < NB; q++) acc[c * NB + q] += S.band[c * NB + q] * S.band[c * NB + q];  /* 平方和 */
                }
            }
            if (do_dl && (idx & 1u) == 0) {               /* 100 Hz：取全段 200 Hz 的偶数下标（dlpipe/inputs.py decimate） */
                int32_t j = (int32_t)(idx >> 1) - t->nd;  /* 相对 100 Hz 任务开始 */
                if (j >= DL_REF0 && j < DL_REF1) for (int c = 0; c < B; c++) t->dlref[c * LR + (j - DL_REF0)] = S.base[c];
                else if (j >= 0 && j < DL_TASK) for (int c = 0; c < B; c++) t->dltask[c * DL_TASK + j] = S.base[c];
            }
        }
        S.st.feat_us += bci_port_micros() - t0;
        bci_port_marker(NODE_FEAT, 0);
        S.ne++; S.st.eeg_samples++;
        check_done();                                     /* 可能刚好齐全 */
    }
    return 0;
}

int bci_stream_nirs(uint32_t first, int n, const float *x) {
    if (!S.ready) return -1;
    if (!(S.need & BCI_NEED_NIRS)) return -23;            /* 本段不需要 fNIRS：不应收到 fNIRS 数据 */
    if (first != S.nn || n < 0 || S.nn + (uint32_t)n < S.nn) return -21;  /* 样本不连续或计数溢出 */
    const int NC = CFG.nirs_ncol, NP = CFG.n_phys, NT = CFG.nirs_task, LN = NIRS_REF1 - NIRS_REF0, S0 = CFG.nirs_start;
    for (int k = 0; k < n; k++) {
        const float *row = x + k * NC;                    /* 72 列光强：前 36 列 760 nm，后 36 列 850 nm */
        uint32_t j = S.nn;
        bci_port_marker(NODE_NIRS, 1);
        uint32_t t0 = bci_port_micros();
        COUNT(CN_NIRS_FRONT);
        for (int p = 0; p < NP; p++)                      /* 任一波长非正或非有限：物理通道锁存到段尾（mlpipe/nirs.py） */
            if (S.n_bad[p] == UINT32_MAX && !(isfinite(row[p]) && row[p] > 0 && isfinite(row[p + NP]) && row[p + NP] > 0))
                S.n_bad[p] = j;
        if (j < (uint32_t)S0) {                           /* 前 S0 个样本：累计 I0 */
            for (int c = 0; c < NC; c++) S.i0sum[c] += row[c];
        } else {                                          /* 光密度 → 浓度 → 0.2 Hz 低通（从第 S0 个样本开始，首个样本稳态初始化） */
            for (int p = 0; p < NP; p++) {
                float hbo = NAN, hbr = NAN;
                if (S.n_bad[p] > j) {                     /* 尚未锁存 */
                    float od1 = -logf(row[p] / (float)(S.i0sum[p] / S0));            /* 760 nm 光密度 */
                    float od2 = -logf(row[p + NP] / (float)(S.i0sum[p + NP] / S0));  /* 850 nm 光密度 */
                    hbo = CFG.inv[0] * od1 + CFG.inv[1] * od2;   /* HbO（μM） */
                    hbr = CFG.inv[2] * od1 + CFG.inv[3] * od2;   /* HbR（μM） */
                }
                S.conc[p] = cascade_step(&CFG.nirs_lp, S.zn + p * S.nirs_z, S.in_ + p * CFG.nirs_lp.nst, hbo);  /* 锁存后为 NaN，与离线一致 */
                S.conc[p + NP] = cascade_step(&CFG.nirs_lp, S.zn + (p + NP) * S.nirs_z, S.in_ + (p + NP) * CFG.nirs_lp.nst, hbr);
            }
        }
        S.st.nirs_us += bci_port_micros() - t0;
        bci_port_marker(NODE_NIRS, 0);
        bci_port_marker(NODE_FEAT, 1);
        t0 = bci_port_micros();
        for (int i = 0; i < MAX_TRIALS; i++) {            /* 累积到进行中的试次 */
            trial_t *t = &S.tr[i];
            if (!t->used) continue;
            int32_t rel = (int32_t)j - t->m0;             /* 相对 10 Hz 任务开始 */
            int w = (rel >= NIRS_REF0 && rel < NIRS_REF1) ? 0 : (rel >= 0 && rel < NT) ? 1 : -1;
            if (w < 0) continue;
            for (int c = 0; c < NC; c++) {                /* 原始光强的最小、最大（平线检查） */
                if (row[c] < t->nmin[w * NC + c]) t->nmin[w * NC + c] = row[c];
                if (row[c] > t->nmax[w * NC + c]) t->nmax[w * NC + c] = row[c];
            }
            if (w == 0) for (int r = 0; r < NC; r++) t->nref[r * LN + (rel - NIRS_REF0)] = S.conc[r];  /* 参考窗浓度 */
            else for (int r = 0; r < NC; r++) t->ntask[r * NT + rel] = S.conc[r];                     /* 任务窗浓度 */
        }
        S.st.feat_us += bci_port_micros() - t0;
        bci_port_marker(NODE_FEAT, 0);
        S.nn++; S.st.nirs_samples++;
        check_done();
    }
    return 0;
}
