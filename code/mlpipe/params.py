"""读取冻结参数文件。所有数值都从 TRAIN-01 的 F01 冻结参数里取，代码里不另写一份，避免抄错。"""
from pathlib import Path  # 从代码位置定位冻结输入
import os  # 读取原始数据目录的环境变量
import json  # 解析 JSON 参数文件
import hashlib  # 计算文件哈希，写进输出，方便核对用的是哪一版参数

# 冻结参数文件的默认位置（TRAIN-01 v1.0 + F01）
DEFAULT_PARAM_PATH = str(Path(__file__).resolve().parents[2].joinpath('项目规划', 'TRAIN-01_冻结参数_F01_20261014.json'))
# 34 个 ABC 候选结构清单的默认位置（TRAIN-01 送审包内，已冻结）
DEFAULT_ABC34_PATH = str(Path(__file__).resolve().parents[2].joinpath('交接输出', '2026-10-14_TRAIN-01_数据核验与ABC可训练协议', 'TRAIN-01_ABC34候选.json'))
# 冻结登记里记录的参数文件哈希，用来确认读到的就是冻结的那一份
FROZEN_PARAM_SHA256 = "0fe3e00bc0d09cf7b668c09714e9488aea448e2e73634414ef2ab9042d0d421a"


def file_sha256(path):
    """返回文件的 SHA-256（十六进制小写）。"""
    h = hashlib.sha256()  # 新建哈希对象
    with open(path, "rb") as f:  # 以字节方式打开
        for block in iter(lambda: f.read(1 << 20), b""):  # 每次读 1 MB，直到读完
            h.update(block)  # 把这一块计入哈希
    return h.hexdigest()  # 返回十六进制字符串


def load_params(path=DEFAULT_PARAM_PATH, require_frozen=True):
    """读取冻结参数，返回字典；require_frozen 为真时核对哈希，不一致就停止。"""
    sha = file_sha256(path)  # 先算文件哈希
    if require_frozen and sha != FROZEN_PARAM_SHA256:  # 与冻结登记不一致
        raise RuntimeError("参数文件哈希与冻结登记不一致，已停止：" + sha)  # 不用未冻结的参数继续
    with open(path, encoding="utf-8") as f:  # 以 UTF-8 读取
        params = json.load(f)  # 解析成字典
    if data_root := os.environ.get("EEG_FNIRS_SHIN2017_ROOT"):
        params["data"]["raw_root"] = str(Path(data_root).resolve())  # 覆盖位置，统计参数不变
    params["_sha256"] = sha  # 把哈希记在字典里，供输出引用
    params["_path"] = path  # 把路径也记下
    return params  # 返回参数字典
