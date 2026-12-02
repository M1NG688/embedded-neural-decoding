"""按单次拟合的持久化提交与复用（训练平台选择协议 §5.3）。
每次拟合完成后：先写数据文件（落盘），再最后写提交清单（含身份与各文件哈希，落盘，原子替换）。
复用时：没有提交清单的视为未完成，作废重做；有清单的必须身份一致、文件哈希一致，否则停止报告，不静默重算。
这里只缓存拟合的结果（成绩与训练记录；最终拟合另存权重），不改变任何数值：同一种子重训与复用的结果相同。"""
import hashlib  # 哈希
import io  # 字节流
import json  # 读写
import os  # 路径
from . import runtime as RT  # 落盘写入

MANIFEST = "COMMIT.json"  # 提交清单文件名后缀


def _sha(b):
    """字节串的 SHA-256。"""
    return hashlib.sha256(b).hexdigest()  # 返回


def _paths(unit_dir, key):
    """某个拟合单元的数据文件与提交清单路径。"""
    return os.path.join(unit_dir, key + ".record.json"), os.path.join(unit_dir, key + ".weights.pt"), os.path.join(unit_dir, key + "." + MANIFEST)  # 返回


def save(unit_dir, key, identity, record, state_dict=None):
    """提交一个拟合单元：record（可 JSON 序列化），可选权重。数据文件先落盘，清单最后写。"""
    import torch  # 权重
    os.makedirs(unit_dir, exist_ok=True)  # 目录
    rec_p, w_p, man_p = _paths(unit_dir, key)  # 路径
    files = {}  # 文件哈希
    rb = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")  # 记录
    RT.write_durable(rec_p, rb); files[os.path.basename(rec_p)] = _sha(rb)  # 写入
    if state_dict is not None:  # 权重
        buf = io.BytesIO(); torch.save(state_dict, buf); wb = buf.getvalue()  # 序列化
        RT.write_durable(w_p, wb); files[os.path.basename(w_p)] = _sha(wb)  # 写入
    RT.write_durable(man_p, json.dumps({"identity": identity, "files": files}, ensure_ascii=False, sort_keys=True))  # 清单最后写（提交标记）


def load(unit_dir, key, identity):
    """读取已提交的拟合单元。返回 (record, state_dict 或 None)；没有提交清单返回 None（作废重做）。
    清单存在但身份不一致、文件缺失或哈希不符：抛出 RuntimeError（停止报告，不静默重算）。"""
    import torch  # 权重
    rec_p, w_p, man_p = _paths(unit_dir, key)  # 路径
    if not os.path.exists(man_p):  # 未提交（包括写到一半的情况）
        return None  # 重做
    try:
        man = json.load(open(man_p, encoding="utf-8"))  # 清单
    except (OSError, ValueError):
        raise RuntimeError(f"拟合单元 {key} 的提交清单损坏，已停止")  # 停止
    if man.get("identity") != identity:  # 身份不符
        raise RuntimeError(f"拟合单元 {key} 的身份与本次运行不符，已停止（不混用）")  # 停止
    out = {}  # 读回
    for name, h in man.get("files", {}).items():  # 逐个文件
        p = os.path.join(unit_dir, name)  # 路径
        if not os.path.exists(p):
            raise RuntimeError(f"拟合单元 {key} 缺少文件，已停止")  # 停止
        b = open(p, "rb").read()  # 内容
        if _sha(b) != h:
            raise RuntimeError(f"拟合单元 {key} 的文件哈希不符（可能被截断或改动），已停止")  # 停止
        out[name] = b  # 保存
    rb = out.get(os.path.basename(rec_p))  # 记录
    if rb is None:
        raise RuntimeError(f"拟合单元 {key} 缺少记录文件，已停止")  # 停止
    record = json.loads(rb.decode("utf-8"))  # 解析
    wb = out.get(os.path.basename(w_p))  # 权重
    sd = torch.load(io.BytesIO(wb), weights_only=False) if wb is not None else None  # 读回
    return record, sd  # 返回


def count_committed(units_root):
    """统计已提交的拟合单元数（用于进度文件）。"""
    n = 0  # 计数
    for d, _, fs in os.walk(units_root):  # 遍历
        n += sum(1 for f in fs if f.endswith("." + MANIFEST))  # 清单数
    return n  # 返回
