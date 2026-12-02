"""v3.2 接板前预检：遍历 29 名被试 × 3 段（共 87 段）的事件标记，只做发送调度核验，不连板、不改数据或模型。
每段输出：平移 delta、各试次带符号残差、残差随时间的斜率；对全部 6 条路线和全路线开关，核验所需样本在数据内、
试次预告先于两路所需的第一个块、块内等待不为负、同时待处理试次不超过板上槽数，并列出每试次的映射时刻。
残差没有剔除阈值：只报告，由人判断（6号 v3.2 审核 1.1）。
用法：python tools/schedule_precheck.py [--subjects 1,2]
"""
import argparse  # 命令行
import datetime  # 时间戳
import json  # 报告
import os  # 路径
import sys  # 导入、退出码

import numpy as np  # 数值

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = os.path.dirname(HERE); ROOT = os.path.dirname(DEPLOY)
sys.path.insert(0, os.path.join(ROOT, "code")); sys.path.insert(0, HERE)
from replay import (session_delta, build_schedule, check_schedule, check_raw_files, ROUTE_NEED, NEED_E1, NEED_EEGNET,
                    NEED_N1, NEED_N3, NEED_NIRSNET)  # 与回放完全相同的调度函数
from export_models import load_local_config  # 本机配置
import bci_deploy as BD  # 读 json

NEEDS = dict(ROUTE_NEED, ALL=NEED_E1 | NEED_EEGNET | NEED_N1 | NEED_N3 | NEED_NIRSNET)  # 6 条路线 + 全路线


def main():
    ap = argparse.ArgumentParser(description="v3.2 发送调度预检（无板）")
    ap.add_argument("--subjects", default="", help="逗号分隔；默认 1～29")
    a = ap.parse_args()
    from mlpipe import params as P, data_io  # 原始数据读取
    cfgl = load_local_config(); params = P.load_params(); chmap = data_io.load_channel_map()
    raw_root = cfgl["data_root"] or params["data"]["raw_root"]
    raw_record = BD.load_json(os.path.join(cfgl["ml_run"], "data_files_sha256.json"))
    subjects = [int(x) for x in a.subjects.split(",") if x] or list(range(1, 30))
    segs, problems = [], []
    for s in subjects:
        check_raw_files(raw_root, s, params, raw_record)  # 原始数据身份
        for sess in data_io.load_subject(raw_root, s, params):
            data_io.validate_session(sess, params, chmap)
            tag = f"被试 {s} 段 {sess.original_session}"
            try:
                delta, resid = session_delta(sess.eeg_onset_ms, sess.nirs_onset_ms)
            except ValueError as e:
                problems.append(f"{tag}：{e}"); continue
            te = np.asarray(sess.eeg_onset_ms, float) / 1000.0
            pairs = [(float(x), float(y)) for x, y in zip(sess.eeg_onset_ms, sess.nirs_onset_ms)]
            seg = dict(subject=s, session=sess.original_session, n_trials=len(pairs), eeg_s=len(sess.eeg) / 200.0, nirs_s=len(sess.nirs) / 10.0,
                       delta_s=delta, resid_s=[float(x) for x in resid], resid_abs_max_s=float(np.max(np.abs(resid))),
                       resid_slope_s_per_s=float(np.polyfit(te, resid, 1)[0]) if len(te) > 1 else None, needs={})
            for name, need in NEEDS.items():
                ev, info = build_schedule(len(sess.eeg), len(sess.nirs), pairs, need, delta)
                bad, most = check_schedule(ev, info, len(sess.eeg), len(sess.nirs))
                problems += [f"{tag} {name}：{b}" for b in bad]
                seg["needs"][name] = dict(problems=bad, max_pending_trials=most, n_events=len(ev), n_preload=sum(1 for e in ev if e[0] < 0),
                                          trials=[{k: (round(v, 6) if isinstance(v, float) else v) for k, v in w.items()} for w in info])
            segs.append(seg)
            print(f"{tag}：试次 {len(pairs)}，delta {delta:.3f} s，最大|残差| {seg['resid_abs_max_s'] * 1000:.1f} ms，"
                  f"斜率 {seg['resid_slope_s_per_s'] * 1000:.3f} ms/s，同时待处理最多 {max(v['max_pending_trials'] for v in seg['needs'].values())}，"
                  f"问题 {sum(len(v['problems']) for v in seg['needs'].values())}", flush=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(DEPLOY, "reports", f"schedule_precheck_{stamp}.json")
    ra = [g["resid_abs_max_s"] for g in segs]
    summary = dict(n_segments=len(segs), n_problems=len(problems), delta_s_min=min(g["delta_s"] for g in segs) if segs else None,
                   delta_s_max=max(g["delta_s"] for g in segs) if segs else None, resid_abs_max_s=max(ra) if ra else None,
                   worst_resid_segments=sorted(([g["subject"], g["session"], g["resid_abs_max_s"]] for g in segs), key=lambda x: -x[2])[:5])
    json.dump(dict(summary=summary, problems=problems, segments=segs, pass_=not problems and len(segs) == 3 * len(subjects)),
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))
    ok = not problems and len(segs) == 3 * len(subjects)
    print(("全部通过" if ok else f"存在问题 {len(problems)} 项：" + "；".join(problems[:5])) + f"。报告：{path}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
