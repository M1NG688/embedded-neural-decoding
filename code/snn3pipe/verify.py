"""SNN-03 外层折输出文件的最小核验（阶段 2 接入）。"""  # 模块说明
import csv  # 读表
import json  # 读记录
import os  # 路径

COLS = {"task", "arm", "subject", "original_session", "trial_ordinal", "label", "accepted", "ops_mult"}  # 必需列


def expected_files(arm):  # 应有文件
    """训练臂三件；C-DEC 只有逐试次。"""  # 函数说明
    out = [f"{arm}_trials.csv"]  # 逐试次
    if arm != "S3-C-DEC":  # 训练臂
        out += [f"{arm}_model.json", f"{arm}_weights.pt"]  # 模型与权重
    return out  # 返回


def verify_fold(d, arms):  # 核验一折
    """检查文件存在、非空、逐试次表头与模型身份。"""  # 函数说明
    for arm in arms:  # 逐臂
        for name in expected_files(arm):  # 逐文件
            p = os.path.join(d, name)  # 路径
            if not os.path.isfile(p) or os.path.getsize(p) == 0:  # 缺失或空
                raise RuntimeError(f"缺少或空文件：{p}")  # 停止
        with open(os.path.join(d, f"{arm}_trials.csv"), encoding="utf-8-sig") as f:  # 表
            header = set(next(csv.reader(f)))  # 表头
        if not COLS <= header:  # 必需列
            raise RuntimeError(f"{arm} 逐试次缺列：{sorted(COLS - header)}")  # 停止
        if arm != "S3-C-DEC":  # 模型
            m = json.load(open(os.path.join(d, f"{arm}_model.json"), encoding="utf-8"))  # 读取
            if m.get("arm") != arm:  # 身份
                raise RuntimeError(f"{arm} 模型记录身份不符")  # 停止