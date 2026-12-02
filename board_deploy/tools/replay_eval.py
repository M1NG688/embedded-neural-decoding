"""回放结果的判定（与通信无关，便于单独测试；BOARD-CODE-01 R2）。

事前规定的判定规则（任何一项不满足即为失败，程序以非零退出）：
1. 每个应运行的（试次, 模型）恰好收到 1 个结果：缺失、重复、多出都算失败；
2. 板上状态必须为 0；
3. 板上接受与离线接受一致；
4. 双方都接受时，板上输出必须是有限数，且误差不超过事前容差：传统路线相对误差 ≤ TOL_LIN（相对 max(1, |离线值|)），深度路线概率绝对误差 ≤ TOL_P；
5. 判别结果一致（传统路线以 0、深度路线以 0.5 为界）；
6.（v3）离线标准答案必须是有限数；深度路线的板上输出与离线答案都必须在 [0, 1] 内；
   应运行清单中不得有重复组合；板上的接受标记必须严格为 0 或 1。
判别翻转如实计数：它可以作为“板上部署的实际准确率”报告，但这一轮就不能称为“接受与判别一致验收通过”。
"""
import math  # 有限性

TOL_LIN = 1e-2  # 传统路线：单精度原始流处理与离线双精度的事前容差（相对）
TOL_P = 1e-2    # 深度路线：概率的事前容差（绝对）


def evaluate(expected, offline, kinds, results):
    """expected：[(试次身份, 模型名)] 应运行的全部组合；
    offline：{(试次身份, 模型名): 离线标准答案}，离线未接受的组合不在其中；
    kinds：{模型名: "LIN" 或 "NET"}；
    results：[(试次身份, 模型名, 结果字典)] 板上收到的全部结果（可能有重复或多出）。
    返回（逐项记录列表, 各模型统计, 是否全部通过）。"""
    got = {}  # 组合 → 收到的结果列表
    for key, name, r in results:
        got.setdefault((key, name), []).append(r)
    rows, stats, ok_all = [], {}, True
    exp_set = set(expected)
    if len(exp_set) != len(expected):  # 应运行清单中有重复组合（v3）
        ok_all = False
        for k in exp_set:
            if expected.count(k) > 1:
                stats.setdefault(k[1], _new())["expected_duplicate"] += 1
    for (key, name), ref in offline.items():  # 离线标准答案本身的检查（v3）
        st = stats.setdefault(name, _new())
        if not (isinstance(ref, float) and math.isfinite(ref)):
            st["offline_invalid"] += 1; ok_all = False
        elif kinds[name] != "LIN" and not (0.0 <= ref <= 1.0):
            st["offline_invalid"] += 1; ok_all = False
    for k in got:  # 多出的结果（不在应运行清单中）
        if k not in exp_set:
            st = stats.setdefault(k[1], _new())
            st["extra"] += 1; ok_all = False
            rows.append(dict(key=k[0], model=k[1], verdict="多出的结果"))
    for key, name in expected:
        st = stats.setdefault(name, _new())
        st["n"] += 1
        rs = got.get((key, name), [])
        ref = offline.get((key, name))  # None 表示离线未接受
        row = dict(key=key, model=name, offline_accepted=ref is not None, offline=ref)
        if not rs:
            st["missing"] += 1; ok_all = False; row["verdict"] = "缺失"; rows.append(row); continue
        if len(rs) > 1:
            st["duplicate"] += 1; ok_all = False; row["verdict"] = "重复"; rows.append(row); continue
        r = rs[0]
        if r.get("accepted") not in (0, 1) or isinstance(r.get("accepted"), float):  # 接受标记必须严格为 0 或 1（v3）
            st["accepted_invalid"] += 1; ok_all = False; row["verdict"] = f"接受标记非法 {r.get('accepted')!r}"; rows.append(row); continue
        row.update(board_accepted=bool(r["accepted"]), board=r["value"], status=r["status"], result=r)
        if r["status"] != 0:
            st["status_error"] += 1; ok_all = False; row["verdict"] = f"状态 {r['status']}"; rows.append(row); continue
        if bool(r["accepted"]) != (ref is not None):
            st["accept_mismatch"] += 1; ok_all = False; row["verdict"] = "接受不一致"; rows.append(row); continue
        if ref is None:  # 双方都未接受
            row["verdict"] = "双方均未接受"; rows.append(row); continue
        v = r["value"]
        if not (isinstance(v, float) and math.isfinite(v)):
            st["nonfinite"] += 1; ok_all = False; row["verdict"] = "输出非有限"; rows.append(row); continue
        lin = kinds[name] == "LIN"
        if not lin and not (0.0 <= v <= 1.0):  # 概率超出 [0, 1]（v3）
            st["out_of_range"] += 1; ok_all = False; row["verdict"] = "概率超出 [0, 1]"; rows.append(row); continue
        if not (isinstance(ref, float) and math.isfinite(ref)):  # 离线答案非有限：已在上面记为失败，这里不再比较
            row["verdict"] = "离线答案非法"; rows.append(row); continue
        err = abs(v - ref) / (max(1.0, abs(ref)) if lin else 1.0)  # 误差
        thr = 0.0 if lin else 0.5  # 判别界
        same = (v > thr) == (ref > thr)
        row.update(err=err, same=same)
        st["max_err"] = max(st["max_err"], err)
        st["checked"] += 1
        if err > (TOL_LIN if lin else TOL_P):
            st["over_tol"] += 1; ok_all = False
        if not same:
            st["flip"] += 1; ok_all = False
        row["verdict"] = "通过" if (same and err <= (TOL_LIN if lin else TOL_P)) else ("判别翻转" if not same else "超出容差")
        rows.append(row)
    if not expected:
        ok_all = False  # 什么都没检查，不能算通过
    for st in stats.values():
        st["pass"] = all(st[k] == 0 for k in ("missing", "duplicate", "extra", "status_error", "accept_mismatch", "nonfinite", "over_tol", "flip",
                                              "expected_duplicate", "offline_invalid", "accepted_invalid", "out_of_range")) and st["n"] > 0
    return rows, stats, ok_all


def _new():
    return dict(n=0, checked=0, missing=0, duplicate=0, extra=0, status_error=0, accept_mismatch=0, nonfinite=0, over_tol=0, flip=0, max_err=0.0,
                expected_duplicate=0, offline_invalid=0, accepted_invalid=0, out_of_range=0)
