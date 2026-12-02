"""传统三条路线的逐试次五类计数（对应板上 C 代码；只读计数，不训练）。

对应行号：
- EEG 基础滤波：bci_stream.c:450-456（cascade_step）；
- E1 频带滤波：bci_stream.c:457-458；
- E1 平方和累积：bci_stream.c:465-476；
- E1 特征：bci_stream.c:293-300；
- fNIRS 前端：bci_stream.c:507-520（光密度、浓度、低通）；
- N1/N3 特征：bci_stream.c:330-358；
- 线性决策：bci_infer.c:16-22；
- LIN_DEC 两路归一化与平均：bci_infer.c:169-171；
- 两类 softmax：bci_infer.c:159。
"""  # 模块说明
from mlpipe import filters  # 滤波节数
from snn2pipe import ops as O2  # 复用前端计数

BANDS = [(4.0, 8.0), (8.0, 13.0), (13.0, 20.0), (20.0, 30.0)]  # E1 四频带


def e1_ops(params):  # E1 特征计数
    """EEG 基础滤波 + 四频带 + 平方和 + 120 个对数比特征。"""  # 函数说明
    stages = [filters.band_stages(200, lo, hi, 2, 2) for lo, hi in BANDS]  # 四频带滤波
    c = O2.plus(O2.eeg_common(params), O2.sos(O2.n_sections(stages), 3000, 30))  # 基础与频带
    acc = {"mult": 30 * 4 * (300 + 1000), "add": 30 * 4 * (300 + 1000), "cmp": 0, "special": 0, "mem": 0}  # 平方和
    feat = {"mult": 0, "add": 0, "cmp": 2 * 120, "special": 3 * 120, "mem": 0}  # 均值、下限、log 比
    return O2.plus(c, acc, feat)  # 返回


def _nirs_feature(kind):  # N1/N3 单行计数
    add = 30 + 100 + 100 + 99  # 参考均值、减均值、任务均值、斜率/模板累加
    if kind == "n1":  # N1
        return {"mult": 100, "add": add, "cmp": 0, "special": 3, "mem": 0}  # 斜率
    return {"mult": 100, "add": add, "cmp": 0, "special": 3, "mem": 0}  # N3 模板


def n1_ops(params):  # N1 特征计数
    """fNIRS 前端 + 72 行 N1（均值、斜率）。"""  # 函数说明
    row = _nirs_feature("n1")  # 单行
    feat = {k: row[k] * 72 for k in O2.KEYS}  # 72 行
    return O2.plus(O2.nirs_common(params), feat)  # 返回


def n3_ops(params):  # N3 特征计数
    """fNIRS 前端 + 72 行 N3（模板系数、均值）。"""  # 函数说明
    row = _nirs_feature("n3")  # 单行
    feat = {k: row[k] * 72 for k in O2.KEYS}  # 72 行
    return O2.plus(O2.nirs_common(params), feat)  # 返回


def head_ops(n):  # 单线性头
    """lin_decision：缺失比较、减均值、除尺度、乘权重、累加。"""  # 函数说明
    return {"mult": n, "add": 2 * n, "cmp": n, "special": n, "mem": 2 * n}  # 返回


def lin_dec_ops(n0, n1):  # 两路线性决策融合
    """两个头 + 两次 norm 除法 + 平均 + softmax。"""  # 函数说明
    c = O2.plus(head_ops(n0), head_ops(n1))  # 两头
    return O2.plus(c, {"mult": 1, "add": 1, "cmp": 1, "special": 3, "mem": 0})  # 组合


def route_ops(route, params):  # 路线计数
    """A-E1-LDA、B-N1-LDA、C-E1-N3-DEC-LDA。"""  # 函数说明
    if route == "A-E1-LDA":  # A
        return O2.plus(e1_ops(params), head_ops(120))  # E1 + 头
    if route == "B-N1-LDA":  # B
        return O2.plus(n1_ops(params), head_ops(144))  # N1 + 头
    if route == "C-E1-N3-DEC-LDA":  # C
        return O2.plus(e1_ops(params), n3_ops(params), lin_dec_ops(120, 144))  # E1 + N3 + 两头
    raise ValueError(f"未知传统路线：{route}")  # 停止