"""DB 训练前质量门。输出每个外折开发和测试的排除数量。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from mlpipe import evaluate
from mlpipe.featuretable import build_subject_table, concat_tables, take_rows
from val2.db_data import db_params, read_subject


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)  # 外部数据根目录
    parser.add_argument("output", type=Path)  # 质量门结果
    args = parser.parse_args()
    t0 = time.perf_counter()
    params = db_params()
    tables = []
    subject_rows = []
    chmap = None
    for subject in range(1, 27):
        sessions, mapping = read_subject(args.data, subject)
        if chmap is not None and mapping != chmap:
            raise ValueError(f"VP{subject:03d} 通道顺序与前面被试不同")
        chmap = mapping
        table, _ = build_subject_table(sessions, params, chmap)
        tables.append(table)
        row = {"subject": subject, "n": int(len(table["label"])),
               "nirs_rejected": int((~evaluate.accept_mask(table, "nirs", params)).sum()),
               "eeg_rejected": int((~evaluate.accept_mask(table, "eeg", params)).sum()),
               "eeg_nonfinite_samples": int(sum((~np.isfinite(s.eeg)).sum() for s in sessions)),
               "nirs_nonfinite_samples": int(sum((~np.isfinite(s.nirs)).sum() for s in sessions))}
        subject_rows.append(row)
        print(json.dumps(row), flush=True)
    pool = concat_tables(tables)
    rows = []
    def counts(mask, task, fold, split):
        tab = take_rows(pool, np.flatnonzero(mask))
        for modality in ("nirs", "eeg", "both"):
            y = tab["label"]
            keep = evaluate.accept_mask(tab, modality, params)
            rows.append({"task": task, "fold": fold, "split": split, "modality": modality,
                         "nominal": len(y), "excluded": int((~keep).sum()), "exclusion_fraction": float((~keep).mean()),
                         "retained_BL": int(np.count_nonzero(keep & (y == 0))),
                         "retained_WG": int(np.count_nonzero(keep & (y == 1)))})
    for fold in range(1, 27):
        held = pool["subject"] == fold
        last = pool["original_session"] == 3
        counts(~held, "T1", fold, "development")
        counts(held, "T1", fold, "test")
        counts(held & ~last, "T2", fold, "development")
        counts(held & last, "T2", fold, "test")
    exceeded = [r for r in rows if r["modality"] == "nirs" and r["exclusion_fraction"] > 0.05]
    doc = {"status": "stop_quality_gate" if exceeded else "pass", "subjects": subject_rows,
           "rows": rows, "exceeded_nirs": exceeded, "channel_map": chmap,
           "elapsed_seconds": time.perf_counter() - t0}
    args.output.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": doc["status"], "exceeded": exceeded, "elapsed_seconds": doc["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    raise SystemExit(2 if exceeded else 0)

if __name__ == "__main__":
    main()
