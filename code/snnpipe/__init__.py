"""第三阶段脉冲神经网络流水线（SNN-01 v1.2 的实现）。输入、划分、标准化、运行机制复用已审核的 dlpipe 与 mlpipe。"""
import os  # 环境变量

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 与第二阶段相同的确定性设置（若用到 GPU）

SNN_CODE_VERSION = "snn-0.2.2"  # 第三阶段代码版本号，写进输出

# 平台适配（训练平台选择协议 §5.6）：按代码实际所在位置（或环境变量 SNN_PROJECT_ROOT）替换前两阶段模块中写死的项目根目录，
# 使同一份代码可在本机、训练机、云端运行；只在运行时替换，不改文件，参数文件的哈希核对照旧。派生的工作进程导入本包时同样执行。
from . import runtime as _RT  # 平台适配
_RT.relocate()  # 路径迁移
