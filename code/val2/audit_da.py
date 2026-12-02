"""VAL2 阶段0：DA（Shin2017 运动想象段）审计；只读，不训练。"""
import json, hashlib, os
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import sys
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from mlpipe import params as P, data_io
OUT = ROOT / "results/VAL2_20261108"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = P.load_params(); ch = data_io.load_channel_map()
    rows = []
    for s in range(1, 30):
        try:
            sess = data_io.load_subject(p["data"]["raw_root"], s, p, sessions=[1, 3, 5])
            rec = {"subject": s, "sessions": [], "ok": True}
            for x in sess:
                lab = data_io.validate_session(x, p, ch)
                rec["sessions"].append({
                    "session": x.original_session, "n": int(len(lab)), "pos": int(lab.sum()),
                    "neg": int((1 - lab).sum()), "eeg_shape": list(x.eeg.shape), "nirs_shape": list(x.nirs.shape),
                    "eeg_fs": float(x.eeg_fs), "nirs_fs": float(x.nirs_fs),
                    "eeg_codes": sorted(int(v) for v in np.unique(x.eeg_codes)),
                    "nirs_codes": sorted(int(v) for v in np.unique(x.nirs_codes)),
                    "alternating_pairs": bool(all(lab[k] != lab[k + 1] for k in range(0, len(lab), 2))),
                })
            rows.append(rec)
        except Exception as e:
            rows.append({"subject": s, "ok": False, "error": repr(e)})
    # 文件路径与 D0 的关系：同一 cnt.mat；用文件大小/修改时间做清单，避免重复读 15GB
    manifest = []
    for s in range(1, 30):
        for kind, sub in (("eeg", "EEG"), ("nirs", "NIRS")):
            base = Path(p["data"]["raw_root"]) / "extracted" / sub / f"subject {s:02d}"
            f = base / "cnt.mat"
            if not f.exists(): continue
            st = f.stat(); manifest.append({"subject": s, "kind": kind, "path": str(f.relative_to(p["data"]["raw_root"])),
                                           "bytes": st.st_size, "mtime_ns": st.st_mtime_ns})
    # 代码/参数冻结哈希
    freeze = {"params": {"path": p["_path"], "sha256": p["_sha256"]},
              "channel_map": {"path": data_io.CHANNEL_MAP_PATH, "sha256": data_io.FROZEN_CHANNEL_MAP_SHA256},
              "code": {}, "data_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
              "da_task": "Shin2017 MI, segments 1/3/5", "db_task": "Shin2018 word generation, pending download"}
    for f in [ROOT / "code/mlpipe/data_io.py", ROOT / "code/mlpipe/featuretable.py", ROOT / "code/mlpipe/evaluate.py",
              ROOT / "code/dlpipe/evaluate.py", ROOT / "code/snn3pipe/evaluate.py"]:
        if f.exists(): freeze["code"][str(f.relative_to(ROOT))] = sha(f)
    obj = {"dataset": "DA", "n_subjects_ok": sum(r["ok"] for r in rows),
           "n_subjects_fail": sum(not r["ok"] for r in rows), "rows": rows,
           "all_sessions_20": all(len(x["sessions"]) == 3 for x in rows if x["ok"]),
           "all_balanced": all(all(x["pos"] == 10 and x["neg"] == 10 for x in r["sessions"]) for r in rows if r["ok"]),
           "all_alternating": all(all(x["alternating_pairs"] for x in r["sessions"]) for r in rows if r["ok"]),
           "file_manifest": manifest, "freeze": freeze,
           "same_record_as_D0": "DA 1/3/5 与 D0 2/4/6 来自同一 subject 的同一 cnt.mat；段不重叠，但共享记录/设备/被试。",
           "T2": {"segments": [1, 3, 5], "test": 5, "development": [1, 3], "eligible": True,
                  "note": "段数=3、开发段=2、最后段两类各10；T2可用，但需把 D0 的 dev 2/4 适配为 1/3。"},
           "DB": {"status": "pending_download", "note": "shin2018_raw 只有 0 字节 NIRS zip 与说明 PDF，EEG zip 尚未出现。"}}
    (OUT / "阶段0_DA审计.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "冻结清单_DA.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: obj[k] for k in ("n_subjects_ok", "n_subjects_fail", "all_sessions_20", "all_balanced", "all_alternating", "T2")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()