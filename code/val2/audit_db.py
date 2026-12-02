"""VAL2 阶段0：DB（Shin2018 词语生成）审计；只读，不训练。"""
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import sys
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import data_io
OUT = ROOT / "results/VAL2_20261108"


def obj(path, key, **kw):
    return loadmat(path, squeeze_me=True, struct_as_record=False, **kw)[key]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ch = data_io.load_channel_map()
    root = Path(r"D:\EEG_fNIRS_Data\shin2018_raw\extracted")
    rows = []
    for i in range(1, 27):
        vp = f"VP{i:03d}"
        rec = {"subject": vp, "ok": True}
        try:
            eeg = obj(root / f"{vp}-EEG" / "cnt_wg.mat", "cnt_wg")
            em = obj(root / f"{vp}-EEG" / "mrk_wg.mat", "mrk_wg")
            nir = obj(root / f"{vp}-NIRS" / "cnt_wg.mat", "cnt_wg")
            nm = obj(root / f"{vp}-NIRS" / "mrk_wg.mat", "mrk_wg")
            rec.update({"eeg_shape": list(np.asarray(eeg.x).shape), "eeg_fs": int(eeg.fs),
                        "eeg_clab": [str(x) for x in np.atleast_1d(eeg.clab)],
                        "nirs_oxy_shape": list(np.asarray(nir.oxy.x).shape), "nirs_fs": int(nir.oxy.fs),
                        "nirs_clab": [str(x) for x in np.atleast_1d(nir.oxy.clab)],
                        "nirs_unit": str(nir.oxy.yUnit), "nirs_signal": str(nir.oxy.signal),
                        "n_trials_eeg_mrk": int(len(np.atleast_1d(em.time))),
                        "eeg_codes": sorted(int(x) for x in np.unique(np.atleast_1d(em.event.desc))),
                        "nirs_codes": sorted(int(x) for x in np.unique(np.atleast_1d(nm.event.desc))),
                        "eeg_times_ms": [int(x) for x in np.atleast_1d(em.time)],
                        "nirs_times_ms": [int(x) for x in np.atleast_1d(nm.time)],
                        "eeg_y": np.atleast_1d(em.y).tolist(), "nirs_y": np.atleast_1d(nm.y).tolist()})
            # 三个 session 是否按 20/20/20 且时间有大间隔
            t = np.atleast_1d(em.time).astype(float)
            gaps = np.diff(t); big = np.flatnonzero(gaps > 5000)
            rec["eeg_big_gaps"] = [(int(i + 1), float(gaps[i])) for i in big]
            rec["n_trials_per_gap"] = [int(x) for x in np.diff([0] + [i + 1 for i in big] + [len(t)])]
        except Exception as e:
            rec = {"subject": vp, "ok": False, "error": repr(e)}
        rows.append(rec)
    # 通道差异
    db_eeg = rows[0].get("eeg_clab", []) if rows and rows[0]["ok"] else []
    db_nirs = rows[0].get("nirs_clab", []) if rows and rows[0]["ok"] else []
    diff = {
        "D0_eeg_n": len(ch["eeg_names"]), "DB_eeg_n": len(db_eeg),
        "eeg_missing_in_DB": [x for x in ch["eeg_names"] if x not in db_eeg],
        "eeg_extra_in_DB": [x for x in db_eeg if x not in ch["eeg_names"]],
        "D0_nirs_n": len(ch["nirs_intensity_names"]), "DB_nirs_n": len(db_nirs),
        "nirs_note": "DB 的 NIRS 是已换算的 oxy/deoxy（mmol/L），不是 D0 的 72 列原始光强；D0 的 0.2Hz 低通、OD/MBLL、参考窗均值都在光强域定义。",
    }
    objout = {"dataset": "DB", "n_subjects_ok": sum(r["ok"] for r in rows), "n_subjects_fail": sum(not r["ok"] for r in rows),
              "rows": rows, "channel_diff": diff,
              "overlap_with_D0": "DB 使用 VP001–VP026；D0 使用 1–29。编号不同，但本地没有可核对的 demographics/身份键，不能证明独立；需官方 metadata 或作者说明。",
              "T2": {"n_sessions": 3, "n_markers": 60, "test": "最后一个 session（20 试次）", "development": "前两个 session（40 试次）",
                     "eligible": "仅当按时间大间隔确实切成 20/20/20 且最后一段两类各 10；当前仅从 markers 推断，NIRS 预处理不匹配使 T2 训练仍不可直接执行。"},
              "blocking": "DB NIRS 是浓度（oxy/deoxy，mmol/L、36 物理通道），而 D0 冻结流程要求 72 列原始光强并执行 OD/MBLL/低通；通道数 28 EEG vs D0 30 脑电也不一致。按任务书‘先停下报告，不临时改’，DB 不能直接套用 9 条冻结路线。"}
    (OUT / "阶段0_DB审计.json").write_text(json.dumps(objout, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: objout[k] for k in ("n_subjects_ok", "n_subjects_fail", "channel_diff", "T2", "blocking")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()