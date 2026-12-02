"""DB 原始数据入口。下游复用 D0 的特征、网络输入和质量门。"""
import hashlib  # 通道映射身份
import json  # 固定映射的编码
import numpy as np  # 信号与标记数组
from scipy.io import loadmat  # 读取原始 MATLAB 文件
from mlpipe.data_io import Session  # 共用会话格式
from mlpipe.eeg import onset_index  # 统一样本边界取整
from mlpipe.params import load_params  # 读取 D0 冻结参数


def _mat(root, subject, modality, stem):
    path = root / f"VP{subject:03d}-{modality}" / f"{stem}_wg.mat"  # 原始文件位置
    return loadmat(path, squeeze_me=True, struct_as_record=False)[f"{stem}_wg"]


def db_params():
    params = load_params()  # 本次调用独立读取，保留磁盘上的 D0 冻结文件
    params["data"]["paired_trials"] = False  # DB 有段内平衡，没有相邻异类配对
    params["eeg"]["brain_channels"] = 28  # 两个 EOG 之外的全部头皮通道
    params["nirs"]["concentration_scale_to_uM"] = 1000.0  # mmol/L 转 µM
    params["splits"]["T2_outer"].update(development_original_sessions=[1, 2], test_original_session=3)
    return params


def _markers(mrk):
    times = np.asarray(mrk.time, dtype=np.float64)  # 本模态的毫秒时刻
    codes = np.asarray(mrk.event.desc, dtype=np.int64)  # 本模态事件码
    y = np.asarray(mrk.y)  # 双行标签
    gaps = np.diff(times)
    if (times.shape != (60,) or codes.shape != (60,) or y.shape != (2, 60)
            or not np.isfinite(times).all() or not (gaps > 0).all()
            or np.asarray(mrk.className).tolist() != ["WG", "BL"]):
        raise ValueError("DB 标记结构、类别名或时间轴不符")
    # 两个段间间隔均超过 60 秒的一半，且明显长于任意段内间隔。
    split = np.sort(np.argsort(gaps)[-2:]) + 1
    if not np.array_equal(split, [20, 40]) or min(gaps[split - 1]) <= max(np.delete(gaps, split - 1)) * 1.5:
        raise ValueError("DB 两个段间间隔无法核实为 20/20/20")
    return times, codes, y


def _segments(x, fs, marks):
    times, codes, y = marks
    # 用段间空档中点分配连续记录，两种模态各自按自己的时钟换算。
    sample_edges = [0, *(onset_index((times[k - 1] + times[k]) / 2, fs) for k in (20, 40)), len(x)]
    for k, (a, b) in enumerate(zip(sample_edges, sample_edges[1:])):
        rows = slice(k * 20, (k + 1) * 20)
        yield x[a:b], times[rows] - a * (1000.0 / fs), codes[rows], y[:, rows]


def read_subject(root, subject):
    eeg = _mat(root, subject, "EEG", "cnt")
    nirs = _mat(root, subject, "NIRS", "cnt")
    em = _markers(_mat(root, subject, "EEG", "mrk"))
    nm = _markers(_mat(root, subject, "NIRS", "mrk"))
    oxy, deoxy = nirs.oxy, nirs.deoxy
    names = [str(c) for c in eeg.clab]
    physical = [str(c) for c in oxy.clab]
    if (str(eeg.yUnit) != "uV" or len(names) != 30 or len(set(names)) != 30
            or not {"HEOG", "VEOG"} <= set(names)):
        raise ValueError(f"VP{subject:03d} 的 EEG 通道或单位不符")
    if (oxy.yUnit != "mmol/L" or deoxy.yUnit != oxy.yUnit or oxy.fs != deoxy.fs
            or oxy.x.shape != deoxy.x.shape or len(physical) != 36 or len(set(physical)) != 36
            or physical != [str(c) for c in deoxy.clab]):
        raise ValueError(f"VP{subject:03d} 的 HbO/HbR 配对或单位不符")
    nirs_names = [f"{c}|{kind}" for kind in ("HbO", "HbR") for c in physical]
    chmap = {"eeg_names": names, "nirs_intensity_names": nirs_names, "nirs_source": "concentration_mmol_L"}
    chmap["_sha256"] = hashlib.sha256(json.dumps(chmap, sort_keys=True).encode()).hexdigest()
    eeg_segments = _segments(np.asarray(eeg.x, dtype=np.float64), float(eeg.fs), em)
    nirs_segments = _segments(np.column_stack((oxy.x, deoxy.x)).astype(np.float64), float(oxy.fs), nm)
    sessions = []
    for number, ((ex, et, ec, ey), (nx, nt, nc, ny)) in enumerate(zip(eeg_segments, nirs_segments), 1):
        sessions.append(Session(subject, number, ex, float(eeg.fs), names, et, ec,
                                nx, float(oxy.fs), nirs_names, nt, nc, ey, ny,
                                nirs_source="concentration_mmol_L"))
    return sessions, chmap
