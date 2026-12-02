/* 板上推理核心：模型的数据结构与推理接口。纯 C99，只依赖标准库，不依赖任何开发板。 */
#ifndef BCI_MODELS_H
#define BCI_MODELS_H

#include <stdint.h>  /* 定长整数 */

#ifdef __cplusplus
extern "C" {  /* 让 Arduino 的 C++ 代码也能调用 */
#endif

/* 模型种类 */
#define BCI_KIND_LIN 1      /* 传统路线单头：填补 → 标准化 → 线性决策（LDA 与线性 SVM 在板上的计算相同） */
#define BCI_KIND_NET1 2     /* 深度路线单路：一路骨架 + 全连接 */
#define BCI_KIND_NET2 3     /* 深度路线特征融合：EEG 一路 + fNIRS 一路，拼接后全连接 */
#define BCI_KIND_LIN_DEC 4  /* 传统路线决策融合：两个头各自的有符号距离（f/‖w‖）取平均 */
#define BCI_KIND_NET_DEC 5  /* 深度路线决策融合：两个单路模型的心算概率取平均 */

/* 骨架种类 */
#define BCI_BR_EEGNET 1     /* EEGNet：时间卷积 → 深度空间卷积 → 可分离卷积 */
#define BCI_BR_FNIRSNET 2   /* fNIRSNet：整窗时间卷积 → Sigmoid → 深度空间卷积 → 逐点卷积 → Sigmoid */

/* 线性决策头：f = b + Σ w_i·(x_i 缺失则取 fill_i，再减 mean_i、除 scale_i) */
typedef struct {
    int n;               /* 特征个数 */
    const float *fill;   /* 训练均值填补 */
    const float *mean;   /* 标准化均值 */
    const float *scale;  /* 标准化尺度 */
    const float *w;      /* 权重 */
    float b;             /* 偏置 */
    float norm;          /* 权重范数 ‖w‖（决策融合用） */
} bci_lin_t;

/* 一路骨架（BN 已在导出时并入卷积）。fNIRSNet 时：kt = T，D = 1，pool1 = pool2 = ksep = 1，wd 不用。 */
typedef struct {
    int type;                   /* 骨架种类 */
    int rows, T;                /* 输入的行数与时间长度 */
    int F1, D, F2;              /* 第一层滤波器数、深度倍数、输出数 */
    int kt, pool1, ksep, pool2; /* 时间核长、池化 1、可分离核长、池化 2 */
    const float *wt;            /* 时间卷积权重 F1×kt */
    const float *bt;            /* 时间卷积偏置 F1（只有 fNIRSNet 用；EEGNet 为 NULL） */
    const float *ws;            /* 深度空间卷积权重 (F1·D)×rows */
    const float *bs;            /* 深度空间卷积偏置 F1·D */
    const float *wd;            /* EEGNet 可分离卷积的深度部分 (F1·D)×ksep */
    const float *wp;            /* 逐点卷积 F2×(F1·D) */
    const float *bp;            /* 逐点卷积偏置 F2 */
} bci_branch_t;

/* 一个可在板上运行的模型 */
typedef struct bci_model_s {
    const char *name;                   /* 名称，例如 "FULL/R1-A" */
    int kind;                           /* 种类，见上面的宏 */
    int n_inputs;                       /* 一次推理需要的输入浮点数个数（融合时两路依次拼接） */
    const bci_lin_t *lin[2];            /* 传统路线的头；决策融合时两个 */
    int n_branch;                       /* 深度路线的骨架数（1 或 2） */
    const bci_branch_t *br[2];          /* 骨架；特征融合时 EEG 在前、fNIRS 在后 */
    const float *wdense;                /* 全连接权重 2×dense_in */
    const float *bdense;                /* 全连接偏置 2 */
    int dense_in;                       /* 全连接输入维数 */
    const struct bci_model_s *sub[2];   /* 深度决策融合的两个单路模型（EEG 在前） */
    /* 以下供第二步（板上从原始数据流计算输入）使用 */
    int need;                           /* 接受条件：1 EEG，2 fNIRS，3 两者 */
    int in_code[2];                     /* 输入种类：线性头为各头的特征，单路网络只用 [0]；见 BCI_IN_* */
    const float *std_mean;              /* fNIRS 网络输入的逐行标准化均值（72 行；其他为 NULL） */
    const float *std_scale;             /* 逐行标准化尺度 */
    const uint8_t *std_off;             /* 训练中没有有效值的行（始终置 0） */
} bci_model_t;

/* 输入种类 */
#define BCI_IN_E1 1        /* 30 个头皮电极 × 3 个频带的对数功率比（90） */
#define BCI_IN_N1 2        /* 72 路血红蛋白 × （均值、斜率）（144） */
#define BCI_IN_N3 3        /* 72 路血红蛋白 × （模板系数、均值）（144） */
#define BCI_IN_EEG_NET 4   /* 30×1000：100 Hz、本试次参考窗标准差归一化 */
#define BCI_IN_NIRS_NET 5  /* 72×100：任务窗减参考窗均值，再按训练统计量逐行标准化 */

/* 由导出工具生成的模型清单（bci_models_gen.c） */
extern const bci_model_t bci_models[];  /* 模型数组 */
extern const int bci_n_models;          /* 模型个数 */

int bci_branch_out_dim(const bci_branch_t *br);   /* 一路骨架输出的特征维数 */
int bci_branch_scratch(const bci_branch_t *br);   /* 一路骨架推理需要的临时浮点数个数 */
int bci_model_scratch(const bci_model_t *m);      /* 某个模型推理需要的临时浮点数个数 */

/* 运行一次推理。x 为输入（个数 n_inputs），scratch 为临时区。
   传统路线输出决策值（>0 判心算；决策融合时为两路距离的平均）；深度路线输出心算概率 p。返回 0 表示成功，负数表示出错。 */
int bci_model_run(const bci_model_t *m, const float *x, float *scratch, float *out);

#ifdef __cplusplus
}
#endif

#endif /* BCI_MODELS_H */
