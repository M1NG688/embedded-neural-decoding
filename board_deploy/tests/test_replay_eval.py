"""回放判定的负例测试（BOARD-CODE-01 R2）：每一种问题都必须判为失败。运行：python tests/test_replay_eval.py"""
import math  # NaN
import os  # 路径
import sys  # 导入
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from replay_eval import evaluate  # 被测函数

K1, K2 = (1, 2, 1), (1, 2, 2)  # 两个试次身份
KINDS = {"LIN": "LIN", "NET": "NET"}


def res(v, acc=1, st=0):
    return dict(value=v, accepted=acc, status=st)  # 构造一个板上结果


def run(expected, offline, results):
    return evaluate(expected, offline, KINDS, results)[2]  # 只看总结论


def main():
    exp = [(K1, "LIN"), (K2, "NET")]
    off = {(K1, "LIN"): -1.5, (K2, "NET"): 0.8}
    cases = {
        "正常（应通过）": (exp, off, [(K1, "LIN", res(-1.5001)), (K2, "NET", res(0.8001))], True),
        "缺失": (exp, off, [(K1, "LIN", res(-1.5))], False),
        "重复": (exp, off, [(K1, "LIN", res(-1.5)), (K1, "LIN", res(-1.5)), (K2, "NET", res(0.8))], False),
        "多出": (exp, off, [(K1, "LIN", res(-1.5)), (K2, "NET", res(0.8)), (K2, "LIN", res(0.1))], False),
        "状态非 0": (exp, off, [(K1, "LIN", res(-1.5, st=-2)), (K2, "NET", res(0.8))], False),
        "NaN 输出（不能与阴性答案同判为 False 而通过）": (exp, off, [(K1, "LIN", res(math.nan)), (K2, "NET", res(0.8))], False),
        "Inf 输出": (exp, off, [(K1, "LIN", res(-1.5)), (K2, "NET", res(math.inf))], False),
        "接受不一致（板上拒绝）": (exp, off, [(K1, "LIN", res(0.0, acc=0)), (K2, "NET", res(0.8))], False),
        "接受不一致（离线拒绝）": (exp, {(K1, "LIN"): -1.5}, [(K1, "LIN", res(-1.5)), (K2, "NET", res(0.8))], False),
        "超出容差但判别相同": (exp, off, [(K1, "LIN", res(-1.6)), (K2, "NET", res(0.8))], False),
        "判别翻转": (exp, {(K1, "LIN"): -0.001, (K2, "NET"): 0.8}, [(K1, "LIN", res(0.001)), (K2, "NET", res(0.8))], False),
        "空清单": ([], {}, [], False),
        "双方都拒绝（应通过）": (exp, {(K2, "NET"): 0.8}, [(K1, "LIN", res(0.0, acc=0)), (K2, "NET", res(0.8))], True),
        "v3 离线答案为 NaN": (exp, {(K1, "LIN"): math.nan, (K2, "NET"): 0.8}, [(K1, "LIN", res(-1.5)), (K2, "NET", res(0.8))], False),
        "v3 离线概率超出 [0,1]（误差在容差内，只能由新规则判出）": (exp, {(K1, "LIN"): -1.5, (K2, "NET"): 1.002}, [(K1, "LIN", res(-1.5)), (K2, "NET", res(1.0))], False),
        "v3 板上概率超出 [0,1]": (exp, {(K1, "LIN"): -1.5, (K2, "NET"): 0.999}, [(K1, "LIN", res(-1.5)), (K2, "NET", res(1.005))], False),
        "v3 应运行清单重复": (exp + [(K1, "LIN")], off, [(K1, "LIN", res(-1.5)), (K2, "NET", res(0.8))], False),
        "v3 接受标记为 2": (exp, off, [(K1, "LIN", res(-1.5, acc=2)), (K2, "NET", res(0.8))], False),
        "v3 接受标记为 0.5": (exp, off, [(K1, "LIN", res(-1.5, acc=0.5)), (K2, "NET", res(0.8))], False),
    }
    bad = 0
    for name, (e, o, r, want) in cases.items():
        got = run(e, o, r)
        ok = got == want
        bad += not ok
        print(f"[{'对' if ok else '错'}] {name}：判定 {'通过' if got else '失败'}，应为 {'通过' if want else '失败'}")
    print("全部负例测试通过" if bad == 0 else f"{bad} 项不符")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
