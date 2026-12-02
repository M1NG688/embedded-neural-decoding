"""SNN-03 的臂登记、候选与种子（阶段 2 定案）。"""  # 模块说明
TRAINED = ["S3-A", "S3-B", "S3-A-PLIF", "S3-B-PLIF"]  # 需要训练的臂（PLIF 只做最终重训）
DEC = {"S3-C-DEC": ("S3-A", "S3-B")}  # 决策融合不训练
ARM_ORDER = ["S3-A", "S3-B", "S3-C-DEC", "S3-A-PLIF", "S3-B-PLIF"]  # 输出顺序
NEED = {"S3-A": "eeg", "S3-B": "nirs", "S3-C-DEC": "both", "S3-A-PLIF": "eeg", "S3-B-PLIF": "nirs"}  # 接受条件
GROUP = {"S3-A": "A", "S3-B": "B", "S3-C-DEC": "C", "S3-A-PLIF": "A", "S3-B-PLIF": "B"}  # 组
REFERENCE = {"A": "R1-A", "B": "R2-B", "C": "R1-C-DEC"}  # 同组参照
STRUCTURE_ID = {"S3-A": 27, "S3-B": 28, "S3-C-DEC": 29, "S3-A-PLIF": 30, "S3-B-PLIF": 31}  # 种子结构号
TASK_ID = {"T1": 1, "T2": 2}  # 任务号
ROUTE = {"S3-A": 3, "S3-B": 3, "S3-C-DEC": 3, "S3-A-PLIF": 3, "S3-B-PLIF": 3}  # 第三阶段路线号
T2_TEST_SESSION = 6  # T2 测试段

A_CANDIDATES = [  # A 组 6 个候选（审核裁剪）
    {"M": 8, "G": 10, "warm": 0},  # 1
    {"M": 16, "G": 10, "warm": 0},  # 2
    {"M": 8, "G": 2, "warm": 0},  # 3
    {"M": 16, "G": 2, "warm": 0},  # 4
    {"M": 8, "G": 10, "warm": 1},  # 5
    {"M": 16, "G": 10, "warm": 1},  # 6
]  # 结束
B_CANDIDATES = [  # B 组 8 个候选（优先级顺序）
    {"M": 4, "G": 5, "warm": 0},  # 1
    {"M": 8, "G": 5, "warm": 0},  # 2
    {"M": 4, "G": 2, "warm": 0},  # 3
    {"M": 4, "G": 5, "warm": 1},  # 4
    {"M": 8, "G": 2, "warm": 0},  # 5
    {"M": 8, "G": 5, "warm": 1},  # 6
    {"M": 4, "G": 2, "warm": 1},  # 7
    {"M": 8, "G": 2, "warm": 1},  # 8
]  # 结束


def candidates(arm):  # 候选列表
    """返回该臂的候选字典；PLIF 只继承主臂选择，没有自己的候选。"""  # 函数说明
    if arm == "S3-A":  # A
        base, K = A_CANDIDATES, 50  # 候选与核长
    elif arm == "S3-B":  # B
        base, K = B_CANDIDATES, 20  # 候选与核长
    else:  # PLIF / C
        return []  # 没有内层候选
    return [dict(c, K=K, index=i, **{"lambda": 0.0}) for i, c in enumerate(base)]  # 加固定字段


def fit_seed(arm, task, outer, cand_index, inner_index):  # 拟合种子
    """沿用第二阶段公式；结构号 27–31。"""  # 函数说明
    return 20261015 + 10 ** 7 * STRUCTURE_ID[arm] + 10 ** 5 * TASK_ID[task] + 1000 * int(outer) + 10 * int(cand_index) + int(inner_index)  # 返回