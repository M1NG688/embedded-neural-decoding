"""L1-ITEM5-LC：传统 A-E1-LDA 试跑（外层被试 1，曲线最小/满档）。"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, data_io, featuretable, structures, evaluate as EV
from mlpipe.featuretable import take_rows, concat_tables
OUT = ROOT / "results/LC5_学习曲线_20261107"
TRIALS = ROOT / "results/ABC_正式_20261014_01/trials"


def build(params, chmap):
    tabs = {}
    for s in range(1, 30):
        sess = data_io.load_subject(params["data"]["raw_root"], s, params)
        tabs[s], _ = featuretable.build_subject_table(sess, params, chmap)
    return tabs


def rows_for(tab, pairs):
    if not pairs: return None
    m = np.zeros(len(tab["label"]), dtype=bool)
    for ses, pid in pairs:
        m |= (tab["original_session"] == ses) & (tab["pair_id"] == pid)
    return take_rows(tab, np.flatnonzero(m))


def ba(tab, st, params):
    fit = EV.Fitted(st, params).fit(tab)
    pr = fit.predict(tab)
    return EV.all_trial_ba(tab["label"], pr["score"], pr["accepted"])


def eval_train_test(train, test, st, params):
    fit = EV.Fitted(st, params).fit(train)
    pr = fit.predict(test)
    return EV.all_trial_ba(test["label"], pr["score"], pr["accepted"])


def main():
    params = P.load_params(); chmap = data_io.load_channel_map(); tabs = build(params, chmap)
    st = [x for x in structures.load_structures()[0] if x["id"] == "A-E1-LDA"][0]
    outer = 1; target = tabs[outer]; test = take_rows(target, np.flatnonzero(target["original_session"] == 6))
    data = json.load(open(OUT / "抽样清单.json", encoding="utf-8"))
    rows = [r for r in data["folds"] if r["outer_subject"] == outer]
    out = []
    for c, levels in ((1, (min(r["level"] for r in rows if r["curve"] == 1), max(r["level"] for r in rows if r["curve"] == 1))),
                      (2, (min(r["level"] for r in rows if r["curve"] == 2), max(r["level"] for r in rows if r["curve"] == 2))),
                      (3, (min(r["level"] for r in rows if r["curve"] == 3), max(r["level"] for r in rows if r["curve"] == 3)))):
        for level in levels:
            rec = [r for r in rows if r["curve"] == c and r["level"] == level and r["repeat"] == 1][0]
            if c == 1:
                train = concat_tables([tabs[s] for s in rec["subjects"]])
            elif c == 2:
                train = rows_for(target, rec["pairs"])
            else:
                train = concat_tables([tabs[s] for s in rec["subjects"]] + ([rows_for(target, rec["pairs"])] if rec["pairs"] else []))
            b = ba(train, st, params); bt = eval_train_test(train, test, st, params)
            out.append({"curve": c, "level": level, "train_trials": len(train["label"]), "train_BA": b, "test_seg6_BA": bt})
    # official segment6 references
    for name, path in (("T1_official", TRIALS / "T1_A-E1-LDA.csv"), ("T2_official", TRIALS / "T2_A-E1-LDA.csv")):
        d = pd.read_csv(path, encoding="utf-8-sig"); d = d[d.outer_fold == outer]
        d = d[d.original_session == 6]
        out.append({"curve": "ref", "level": name, "test_seg6_BA": EV.all_trial_ba(d.label.to_numpy(), d.score.to_numpy(), d.accepted.to_numpy().astype(bool))})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "传统LDA_试跑.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()