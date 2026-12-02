"""第三阶段补充路线 SNN-02 的实现（补充方案 v0.3.1，绑定 SHA-256 6727f57f…）。
PLIF 定义、LI 读出、训练安全规则沿用 SNN-01 v1.3（snnpipe）；路线一的卷积骨架复用第二阶段已审核的 dlpipe 网络。"""
import snnpipe  # 先导入 SNN-01 包：完成平台路径迁移与确定性设置（只读复用，不改 SNN-01 代码）

SNN2_CODE_VERSION = "snn2-0.1.1"  # SNN-02 代码版本号，写进输出（0.1.1：取消截止策略 + 一次性固定清单迁移）
PLAN_SHA256 = "6727f57fc32b071c6f1e24f75c4ee99344ee19d5dc6c9fd0e18f691f077dbbb9"  # 绑定的方案正文哈希（6号 v0.3.1 PASS 后的版本）
SOURCE_REGISTRY_SHA256 = "a93c1d90eea70658495af54ba770a3f317469834a28b476238ac0479ffed448c"  # 第二阶段来源登记（独立锚；登记送审后绑定）
SOURCE_REGISTRY_NAME = "SNN-02_第二阶段来源登记_20261029.json"  # 登记文件名（位于项目规划目录）
