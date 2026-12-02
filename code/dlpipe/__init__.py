"""第二阶段深度学习流水线（DL-01 v1.1 的实现：共用部分 + 第一条路线 EEGNet）。前端、划分、指标复用第一阶段已审核的 mlpipe。"""
import os  # 环境变量

# 必须在 CUDA 初始化之前设置（DL-01 v1.1 第 5.4 节）：确定性的 cuBLAS 工作区
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 已设置则保留

DL_CODE_VERSION = "dl-0.1.2"  # 第二阶段代码版本号，写进输出
