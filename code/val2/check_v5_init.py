"""核对 V5 初始权重：seed 必须在模型创建前。"""
import argparse, hashlib, json, sys
from pathlib import Path
import torch
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
sys.path.insert(0, str(ROOT / "code"))
from snn3pipe import config as C3
from val2.da_full2 import V5

ap = argparse.ArgumentParser(); ap.add_argument("--task", default="T1"); ap.add_argument("--outer", type=int, default=1); a = ap.parse_args()
cfg = json.load(open(ROOT / f"results/SNN3_formal_20261104/folds/{a.task}_s{a.outer:02d}/S3-A_model.json", encoding="utf-8"))
c = cfg["chosen_candidate"]; seed = C3.fit_seed("S3-A", a.task, a.outer, int(c["index"]), 0) + 5
torch.set_num_threads(2)
torch.manual_seed(seed)
m = V5(30, 1000, c["M"], c["G"], c["K"])
h = hashlib.sha256()
for k, v in sorted(m.state_dict().items()):
    h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
print(json.dumps({"task": a.task, "outer": a.outer, "seed": seed, "candidate": c, "init_sha256": h.hexdigest()}, ensure_ascii=False))