/* 板上信号处理：原始 EEG / fNIRS 数据流 → 因果滤波 → 试次窗口 → 特征 → 模型。纯 C99，不依赖开发板。
   全部数值规则与离线代码（code/mlpipe、code/dlpipe）相同，参数由 tools/export_signal.py 从冻结参数生成。 */
#ifndef BCI_SIGNAL_H
#define BCI_SIGNAL_H

#include <stdint.h>  /* 定长整数 */

#ifdef __cplusplus
extern "C" {
#endif

/* 一级滤波：若干个二阶节（每节 b0 b1 b2 a0 a1 a2）与稳态初值 zi（每节 2 个，乘以本级第一个输入样本） */
typedef struct {
    int nsec;           /* 二阶节个数 */
    const float *sos;   /* nsec×6 */
    const float *zi;    /* nsec×2 */
} bci_stage_t;

/* 若干级串联（例如 高通 → 陷波 → 低通） */
typedef struct {
    int nst;                  /* 级数 */
    const bci_stage_t *st;    /* 各级 */
} bci_cascade_t;

/* 信号处理参数（生成） */
typedef struct {
    int eeg_fs, eeg_nch, n_brain;   /* EEG 采样率、总通道数（含眼电）、头皮电极数 */
    const int16_t *brain_idx;       /* 头皮电极在原始通道中的位置（按原顺序） */
    bci_cascade_t eeg_base;         /* 基础滤波：高通 → 陷波 → 低通 */
    int n_bands;                    /* E1 频带数 */
    const bci_cascade_t *eeg_band;  /* 各频带：高通 → 低通（作用在基础滤波输出上） */
    float e1_eps;                   /* 功率下限 */
    int nirs_fs, nirs_ncol, n_phys; /* fNIRS 采样率、光强列数（72）、物理通道数（36） */
    int nirs_start;                 /* 浓度转换与低通的起点（I0 用前 nirs_start 个样本） */
    float inv[4];                   /* 由两个波长的光密度解出 HbO、HbR 的 2×2 矩阵（已含 μM 换算） */
    bci_cascade_t nirs_lp;          /* 0.2 Hz 低通 */
    int nirs_task;                  /* fNIRS 任务窗样本数（100） */
    const float *tc;                /* 任务窗时间轴去均值（秒），斜率用 */
    float tc_ss;                    /* Σ tc² */
    const float *qc;                /* N3 模板去均值 */
    float qc_ss;                    /* Σ qc² */
    int min_eeg, min_nirs;          /* 接受条件：有效头皮电极数、有效物理通道数下限 */
} bci_sigcfg_t;

extern const bci_sigcfg_t bci_sig;  /* 由导出工具生成（bci_signal_gen.c） */

/* 本段记录需要的处理（BOARD-CODE-01 R1：只测一条路线时，不做与它无关的计算） */
#define BCI_NEED_E1 1        /* EEG 基础滤波 + 频带滤波 + E1 */
#define BCI_NEED_EEGNET 2    /* EEG 基础滤波 + 100 Hz 窗口 + 网络输入 */
#define BCI_NEED_N1 4        /* fNIRS 共同前端 + N1（均值、斜率） */
#define BCI_NEED_N3 8        /* fNIRS 共同前端 + N3（模板系数、均值） */
#define BCI_NEED_NIRSNET 16  /* fNIRS 共同前端 + 网络输入 */
#define BCI_NEED_NIRS (BCI_NEED_N1 | BCI_NEED_N3 | BCI_NEED_NIRSNET)  /* 任一 fNIRS 输出：共同前端（浓度、低通、有效性）都要运行 */
#define BCI_NEED_ALL 31      /* 全部处理（只用于一致性核对，不用于效能比较） */

/* 结果回调由协议层提供：每个试次、每个模型完成时调用一次。
   时间口径（BOARD-CODE-01 R3）：
     feat_us  ：数据齐全后本试次的有效性判断与特征计算（各模型共用一次；连续滤波与窗口累积不在其内，见统计）；
     prep_us  ：本模型的输入整理（复制、fNIRS 逐行标准化）；
     infer_us ：本模型的推理；
     tail_us  ：从本试次所需数据齐全到本结果就绪的板上时间，含本试次此前各模型及其结果发送；
   这些都不是完整任务时延：完整时延还包括 10 秒观测期、数据传输与等待，由电脑端另测。 */
typedef struct {
    uint32_t trial_id;      /* 试次编号（电脑端给出） */
    uint16_t model;         /* 模型号 */
    uint8_t accepted;       /* 是否满足接受条件（不满足时不输出分数） */
    int8_t status;          /* 0 成功；负数为出错 */
    float value;            /* 传统路线为决策值，深度路线为心算概率 */
    uint32_t prep_us;       /* 输入整理 */
    uint32_t infer_us;      /* 推理 */
    uint32_t feat_us;       /* 特征 */
    uint32_t tail_us;       /* 数据齐全 → 本结果就绪 */
    uint16_t n_valid_eeg;   /* 有效头皮电极数 */
    uint16_t n_valid_nirs;  /* 有效 fNIRS 物理通道数 */
} bci_result_t;

/* 各节点的累计耗时（微秒）与次数，用于报告和能耗分摊 */
typedef struct {
    uint64_t eeg_us, nirs_us, feat_us, model_us;  /* EEG 滤波、fNIRS 处理、特征（含窗口累积）、模型（含输入整理） */
    uint32_t eeg_samples, nirs_samples, trials, results;  /* 处理的样本数、完成的试次数、输出的结果数 */
    uint32_t live_bytes, live_blocks, peak_bytes;         /* 数据流当前占用的内存（字节、块数）与峰值（v3：内存口径） */
} bci_stats_t;

int bci_stream_init(float *model_scratch);                    /* 申请框架常驻内存（模型输入组装区；临时区与协议层共用），返回 0 表示成功 */
int bci_stream_begin(int need);                               /* 新的一段记录开始：释放上一段的全部缓冲，按 need（BCI_NEED_* 的组合）重新申请 */
void bci_stream_end(void);                                    /* 结束当前一段：释放全部按段申请的缓冲（只留框架常驻部分） */
int bci_stream_trial(uint32_t id, double eeg_onset_ms, double nirs_onset_ms,
                     int n_models, const uint16_t *models);   /* 预告一个试次；须在参考窗开始之前，返回 0 表示接受 */
int bci_stream_eeg(uint32_t first, int n, const float *x);    /* n 个 EEG 样本（每个 eeg_nch 个值）；first 须等于已收样本数 */
int bci_stream_nirs(uint32_t first, int n, const float *x);   /* n 个 fNIRS 样本（每个 nirs_ncol 个值） */
uint32_t bci_stream_count(int modality);                      /* 已收样本数：0 EEG，1 fNIRS */
const bci_stats_t *bci_stream_stats(void);                    /* 累计统计 */
void bci_stream_on_result(void (*cb)(const bci_result_t *r)); /* 设置结果回调 */

#ifdef __cplusplus
}
#endif

#endif /* BCI_SIGNAL_H */
