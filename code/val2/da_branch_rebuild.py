"""VAL2 补件1：从 DA 补跑输入重建 C 路线实际使用的 E1/N3 两个头。"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, structures, evaluate as EV
from mlpipe.featuretable import take_rows
from dlpipe import evaluate as DE
OUT = ROOT / "results/VAL2_20261108/DA离线补件_20261109/分支重建"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = P.load_params()
    z = np.load(ROOT / "results/VAL2_20261108/DA折1/pool.npz"); pool = DE.Pool.__new__(DE.Pool)
    pool.t = {k[3:]: z[k] for k in z.files if k.startswith("t__")}; pool.x = {k[3:]: z[k] for k in z.files if k.startswith("x__")}
    pool.subjects = sorted(int(s) for s in np.unique(pool.t["subject"]))
    st = [x for x in structures.load_structures()[0] if x["id"] == "C-E1-N3-DEC-LDA"][0]
    checks = []
    for outer in range(1, 30):
        fp = OUT / f"s{outer:02d}.npz"
        if fp.exists(): continue
        oldf = ROOT / f"results/VAL2_20261108/DA补跑/s{outer:02d}.npz"
        old = np.load(oldf); rec = {}; t0 = time.perf_counter()
        for task in ["T1", "T2"]:
            if task == "T1":
                dev = np.flatnonzero(pool.t["subject"] != outer); test = np.flatnonzero(pool.t["subject"] == outer)
            else:
                dev = np.flatnonzero((pool.t["subject"] == outer) & np.isin(pool.t["original_session"], [1, 3]))
                test = np.flatnonzero((pool.t["subject"] == outer) & (pool.t["original_session"] == 5))
            tab = take_rows(pool.t, test)
            fit = EV.Fitted(st, params).fit(take_rows(pool.t, dev))
            pr = fit.predict(tab)
            e1 = pr["distance_eeg"]; n3 = pr["distance_nirs"]; acc = pr["accepted"].astype(bool)
            score = pr["score"]
            rec[f"{task}__label"] = tab["label"].astype(np.int8)
            rec[f"{task}__subject"] = tab["subject"].astype(np.int16)
            rec[f"{task}__session"] = tab["original_session"].astype(np.int8)
            rec[f"{task}__trial"] = tab["trial_ordinal"].astype(np.int16)
            rec[f"{task}__E1-LDA__score"] = np.asarray(e1, np.float64)
            rec[f"{task}__N3-LDA__score"] = np.asarray(n3, np.float64)
            rec[f"{task}__branch__acc"] = acc
            rec[f"{task}__reconstructed__score"] = np.asarray(score, np.float64)
            # 与旧融合记录对齐
            ok = np.array_equal(rec[f"{task}__subject"], old[f"{task}__subject"]) and np.array_equal(rec[f"{task}__label"], old[f"{task}__label"])
            op = old[f"{task}__C-E1-N3-DEC-LDA__p"]; oa = old[f"{task}__C-E1-N3-DEC-LDA__acc"].astype(bool)
            maxabs = float(np.nanmax(np.abs(score - op))) if len(score) else 0.0
            p_old = op > 0; p_new = score > 0
            ba_old = EV.all_trial_ba(tab["label"], op, oa); ba_new = EV.all_trial_ba(tab["label"], score, acc)
            checks.append({"outer": outer, "task": task, "aligned": bool(ok), "n": int(len(score)),
                           "max_abs_score_diff": maxabs, "accepted_equal": bool(np.array_equal(acc, oa)),
                           "ba_old": float(ba_old), "ba_new": float(ba_new),
                           "pred_disagree": int(np.sum((p_old != p_new) & oa & acc))})
        np.savez_compressed(fp, **rec)
        (OUT / f"s{outer:02d}.json").write_text(json.dumps({"outer": outer, "seconds": time.perf_counter() - t0}, ensure_ascii=False), encoding="utf-8")
        print(f"s{outer:02d} {time.perf_counter() - t0:.1f}s", flush=True)
    (OUT / "核对.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ALL DONE", len(checks), flush=True)


if __name__ == "__main__": main()