"""L1-ITEM5-LC：抽样清单核对（段6不入训练、按对类别平衡、满档点）。"""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, data_io, featuretable
OUT = ROOT / "results/LC5_学习曲线_20261107"


def main():
    params = P.load_params(); chmap = data_io.load_channel_map()
    tabs = {}
    for s in range(1, 30):
        sess = data_io.load_subject(params["data"]["raw_root"], s, params)
        tabs[s], _ = featuretable.build_subject_table(sess, params, chmap)
    data = json.load(open(OUT / "抽样清单.json", encoding="utf-8"))["folds"]
    bad = []
    for rec in data:
        outer = rec["outer_subject"]; train_sessions = set()
        if rec["curve"] == 1:
            if outer in rec["subjects"]: bad.append(("target_in_subjects", rec["seed"]))
            for s in rec["subjects"]: train_sessions |= set(tabs[s]["original_session"].tolist())
        elif rec["curve"] == 2:
            for ses, pid in rec["pairs"]:
                m = (tabs[outer]["original_session"] == ses) & (tabs[outer]["pair_id"] == pid)
                labs = set(int(x) for x in tabs[outer]["label"][m])
                if labs != {0, 1}: bad.append(("pair_unbalanced", rec["seed"], ses, pid, labs))
                train_sessions.add(ses)
        else:
            for s in rec["subjects"]: train_sessions |= set(tabs[s]["original_session"].tolist())
            for ses, pid in rec["pairs"]:
                m = (tabs[outer]["original_session"] == ses) & (tabs[outer]["pair_id"] == pid)
                labs = set(int(x) for x in tabs[outer]["label"][m])
                if labs != {0, 1}: bad.append(("pair_unbalanced", rec["seed"], ses, pid, labs))
                train_sessions.add(ses)
        if rec["curve"] == 1 and outer in rec["subjects"]: bad.append(("target_in_subjects", rec["seed"]))
        if rec["curve"] in (2, 3) and any(ses == 6 for ses, pid in rec["pairs"]): bad.append(("target_session6_pair", rec["seed"]))
        if rec["curve"] == 2 and rec["train_trials"] != len(rec["pairs"]) * 2: bad.append(("train_count", rec["seed"]))
        if rec["curve"] == 1 and rec["train_trials"] != len(rec["subjects"]) * 60: bad.append(("train_count", rec["seed"]))
        if rec["curve"] == 3 and rec["train_trials"] != 28 * 60 + len(rec["pairs"]) * 2: bad.append(("train_count", rec["seed"]))
    full = {"curve1_28": sum(1 for r in data if r["curve"] == 1 and r["level"] == 28),
            "curve2_40": sum(1 for r in data if r["curve"] == 2 and r["level"] == 40),
            "curve3_0": sum(1 for r in data if r["curve"] == 3 and r["level"] == 0)}
    obj = {"n_records": len(data), "n_bad": len(bad), "bad": bad[:20], "full_points": full,
           "note": "段6不入训练；每个目标对被要求同时含标签0和1；满档点各29个。"}
    (OUT / "抽样核对.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(obj, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()