/* 板上推理核心的实现：线性决策头、EEGNet、fNIRSNet 与两种融合。全部用单精度浮点，便于在只有单精度硬件浮点的单片机上运行。 */
#include <math.h>        /* expf、expm1f、isnan */
#include "bci_models.h"  /* 数据结构与接口 */

/* ELU（alpha = 1）：正数原样输出，负数输出 e^x − 1 */
static float elu(float v) {
    return v > 0.0f ? v : expm1f(v);  /* 与 PyTorch 的 ELU 定义相同 */
}

/* Sigmoid */
static float sigm(float v) {
    return 1.0f / (1.0f + expf(-v));  /* 与 torch.sigmoid 相同 */
}

/* 线性头：缺失值填训练均值 → 逐特征标准化 → 线性决策值 */
static float lin_decision(const bci_lin_t *h, const float *x) {
    float f = h->b;                                  /* 从偏置开始累加 */
    for (int i = 0; i < h->n; i++) {                 /* 逐个特征 */
        float v = isnan(x[i]) ? h->fill[i] : x[i];   /* 缺失（NaN）时用训练均值填补 */
        f += h->w[i] * ((v - h->mean[i]) / h->scale[i]);  /* 标准化后乘权重 */
    }
    return f;                                        /* 返回决策值 */
}

int bci_branch_out_dim(const bci_branch_t *br) {
    if (br->type == BCI_BR_FNIRSNET) return br->F2;  /* fNIRSNet 输出 F2 个值 */
    return br->F2 * ((br->T / br->pool1) / br->pool2);  /* EEGNet：F2 × 两次池化后的长度（池化丢弃尾部不足的部分） */
}

int bci_branch_scratch(const bci_branch_t *br) {
    if (br->type == BCI_BR_FNIRSNET) return br->F1 * br->rows + br->F1;  /* 第一层输出 + 空间卷积输出 */
    int L1 = br->T / br->pool1;           /* 第一次池化后的长度 */
    int C = br->F1 * br->D;               /* 深度空间卷积的输出通道数 */
    return br->T + br->D * br->T + 2 * C * L1;  /* 一行卷积 + 一组空间输出 + 池化结果 + 可分离深度卷积结果 */
}

int bci_model_scratch(const bci_model_t *m) {
    if (m->kind == BCI_KIND_LIN || m->kind == BCI_KIND_LIN_DEC) return 0;  /* 线性头不需要临时区 */
    if (m->kind == BCI_KIND_NET_DEC) {                /* 两个子模型依次运行，共用临时区 */
        int a = bci_model_scratch(m->sub[0]), b = bci_model_scratch(m->sub[1]);  /* 各自需求 */
        return a > b ? a : b;                         /* 取最大 */
    }
    int most = 0;                                     /* 各骨架中最大的临时需求（骨架依次运行，可以共用） */
    for (int b = 0; b < m->n_branch; b++) {           /* 逐个骨架 */
        int s = bci_branch_scratch(m->br[b]);         /* 该骨架的需求 */
        if (s > most) most = s;                       /* 取最大 */
    }
    return m->dense_in + most;                        /* 特征区 + 骨架临时区 */
}

/* fNIRSNet 骨架：x 为 rows×T，feat 写出 F2 个特征 */
static void run_fnirsnet(const bci_branch_t *br, const float *x, float *scratch, float *feat) {
    const int R = br->rows, T = br->T, F1 = br->F1;  /* 尺寸 */
    float *s1 = scratch;                              /* 第一层输出 F1×rows */
    float *s2 = s1 + F1 * R;                          /* 空间卷积输出 F1 */
    for (int f = 0; f < F1; f++)                      /* 整窗时间卷积（含 BN1）→ Sigmoid */
        for (int r = 0; r < R; r++) {                 /* 逐行 */
            float s = br->bt[f];                      /* 偏置 */
            for (int t = 0; t < T; t++) s += br->wt[f * T + t] * x[r * T + t];  /* 整窗加权 */
            s1[f * R + r] = sigm(s);                  /* 激活 */
        }
    for (int f = 0; f < F1; f++) {                    /* 深度空间卷积：每个滤波器跨行加权 */
        float s = br->bs[f];                          /* 偏置 */
        for (int r = 0; r < R; r++) s += br->ws[f * R + r] * s1[f * R + r];  /* 加权 */
        s2[f] = s;                                    /* 写出（这一层后面没有激活） */
    }
    for (int q = 0; q < br->F2; q++) {                /* 逐点卷积（含 BN2）→ Sigmoid */
        float s = br->bp[q];                          /* 偏置 */
        for (int f = 0; f < F1; f++) s += br->wp[q * F1 + f] * s2[f];  /* 加权 */
        feat[q] = sigm(s);                            /* 激活 */
    }
}

/* EEGNet 骨架：x 为 rows×T（行优先），feat 写出 F2×L2 个特征（展平顺序：通道在前、时间在后） */
static void run_eegnet(const bci_branch_t *br, const float *x, float *scratch, float *feat) {
    const int T = br->T, R = br->rows, D = br->D, C = br->F1 * br->D;  /* 常用尺寸 */
    const int L1 = T / br->pool1, L2 = L1 / br->pool2;                  /* 两次池化后的长度 */
    const int pl = (br->kt - 1) / 2;                                    /* 时间卷积左补边（长度不变的补边） */
    const int pl2 = (br->ksep - 1) / 2;                                 /* 可分离卷积左补边 */
    float *row = scratch;                 /* 一行时间卷积的结果，长度 T */
    float *grp = row + T;                 /* 一组（D 个）空间卷积输出，D×T */
    float *pooled = grp + D * T;          /* ELU + 池化 1 之后，C×L1 */
    float *sep = pooled + C * L1;         /* 可分离卷积深度部分的输出，C×L1 */

    for (int f = 0; f < br->F1; f++) {                    /* 逐个时间滤波器（每个滤波器对应 D 个空间输出） */
        const float *w = br->wt + f * br->kt;             /* 该滤波器的时间核 */
        for (int i = 0; i < D * T; i++) grp[i] = 0.0f;    /* 清零这一组的累加区 */
        for (int r = 0; r < R; r++) {                     /* 逐行（逐个电极或血氧通道） */
            const float *xr = x + r * T;                  /* 该行输入 */
            for (int t = 0; t < T; t++) {                 /* 时间卷积：补零、长度不变 */
                float s = 0.0f;                           /* 累加 */
                for (int k = 0; k < br->kt; k++) {        /* 核内逐点 */
                    int idx = t + k - pl;                 /* 对应的输入位置 */
                    if (idx >= 0 && idx < T) s += w[k] * xr[idx];  /* 越界处视为 0 */
                }
                row[t] = s;                               /* 写入这一行的卷积结果 */
            }
            for (int d = 0; d < D; d++) {                 /* 把这一行加权累加到 D 个空间输出 */
                float ws = br->ws[(f * D + d) * R + r];   /* 空间权重 */
                float *g = grp + d * T;                   /* 第 d 个输出 */
                for (int t = 0; t < T; t++) g[t] += ws * row[t];  /* 累加 */
            }
        }
        for (int d = 0; d < D; d++) {                     /* 这一组完成：加偏置、ELU、平均池化 */
            int o = f * D + d;                            /* 输出通道号 */
            float b = br->bs[o];                          /* 偏置 */
            for (int l = 0; l < L1; l++) {                /* 逐个池化窗口 */
                float s = 0.0f;                           /* 窗口内求和 */
                for (int j = 0; j < br->pool1; j++) s += elu(grp[d * T + l * br->pool1 + j] + b);  /* 先激活再求和 */
                pooled[o * L1 + l] = s / (float)br->pool1;  /* 平均 */
            }
        }
    }
    for (int c = 0; c < C; c++) {                         /* 可分离卷积的深度部分：每个通道一条核，补零、长度不变 */
        const float *w = br->wd + c * br->ksep;           /* 该通道的核 */
        for (int l = 0; l < L1; l++) {                    /* 逐个时间点 */
            float s = 0.0f;                               /* 累加 */
            for (int k = 0; k < br->ksep; k++) {          /* 核内逐点 */
                int idx = l + k - pl2;                    /* 对应位置 */
                if (idx >= 0 && idx < L1) s += w[k] * pooled[c * L1 + idx];  /* 越界视为 0 */
            }
            sep[c * L1 + l] = s;                          /* 写出 */
        }
    }
    for (int q = 0; q < br->F2; q++) {                    /* 逐点卷积（含 BN3）→ ELU → 平均池化 2 */
        const float *w = br->wp + q * C;                  /* 该输出通道的权重 */
        for (int l2 = 0; l2 < L2; l2++) {                 /* 逐个池化窗口 */
            float acc = 0.0f;                             /* 窗口内求和 */
            for (int j = 0; j < br->pool2; j++) {         /* 窗口内逐点 */
                int l = l2 * br->pool2 + j;               /* 时间位置 */
                float s = br->bp[q];                      /* 从偏置开始 */
                for (int c = 0; c < C; c++) s += w[c] * sep[c * L1 + l];  /* 跨通道加权 */
                acc += elu(s);                            /* 激活后累加 */
            }
            feat[q * L2 + l2] = acc / (float)br->pool2;   /* 平均，按“通道在前、时间在后”展平 */
        }
    }
}

/* 单路或特征融合网络：输出心算概率 */
static int run_net(const bci_model_t *m, const float *x, float *scratch, float *out) {
    float *feat = scratch;                                /* 拼接特征区 */
    float *work = scratch + m->dense_in;                  /* 骨架临时区 */
    int off_in = 0, off_feat = 0;                         /* 输入与特征的偏移 */
    for (int b = 0; b < m->n_branch; b++) {               /* 依次运行各骨架（融合时 EEG 在前） */
        const bci_branch_t *br = m->br[b];                /* 当前骨架 */
        if (br->type == BCI_BR_FNIRSNET) run_fnirsnet(br, x + off_in, work, feat + off_feat);  /* fNIRSNet */
        else run_eegnet(br, x + off_in, work, feat + off_feat);  /* EEGNet */
        off_in += br->rows * br->T;                       /* 下一路的输入紧接在后 */
        off_feat += bci_branch_out_dim(br);               /* 下一路的特征紧接在后 */
    }
    if (off_feat != m->dense_in || off_in != m->n_inputs) return -3;  /* 尺寸不符说明导出有误 */
    float z[2];                                           /* 两类的输出（未归一化） */
    for (int j = 0; j < 2; j++) {                         /* 逐类 */
        float s = m->bdense[j];                           /* 偏置 */
        for (int i = 0; i < m->dense_in; i++) s += m->wdense[j * m->dense_in + i] * feat[i];  /* 加权求和 */
        z[j] = s;                                         /* 写入 */
    }
    *out = 1.0f / (1.0f + expf(z[0] - z[1]));             /* 两类 softmax 中“心算”类的概率 */
    return 0;                                             /* 成功 */
}

int bci_model_run(const bci_model_t *m, const float *x, float *scratch, float *out) {
    float v = 0.0f;                                       /* 输出 */
    int st = 0;                                           /* 状态 */
    if (m->kind == BCI_KIND_LIN) {                        /* 传统单头 */
        v = lin_decision(m->lin[0], x);                   /* 决策值 */
    } else if (m->kind == BCI_KIND_LIN_DEC) {             /* 传统决策融合 */
        float d0 = lin_decision(m->lin[0], x) / m->lin[0]->norm;              /* EEG 头的有符号距离 */
        float d1 = lin_decision(m->lin[1], x + m->lin[0]->n) / m->lin[1]->norm;  /* fNIRS 头的有符号距离（输入紧接在后） */
        v = 0.5f * (d0 + d1);                             /* 等权平均 */
    } else if (m->kind == BCI_KIND_NET_DEC) {             /* 深度决策融合 */
        float pa = 0.0f, pb = 0.0f;                       /* 两路概率 */
        st = bci_model_run(m->sub[0], x, scratch, &pa);   /* EEG 模型 */
        if (st == 0) st = bci_model_run(m->sub[1], x + m->sub[0]->n_inputs, scratch, &pb);  /* fNIRS 模型（输入紧接在后） */
        v = 0.5f * (pa + pb);                             /* 等权平均 */
    } else {                                              /* 深度单路或特征融合 */
        st = run_net(m, x, scratch, &v);                  /* 网络 */
    }
    if (st != 0) return st;                               /* 子步骤出错 */
    if (!isfinite(v)) return -2;                          /* 非有限值报错，不输出 */
    *out = v;                                             /* 写出 */
    return 0;                                             /* 成功 */
}
