"""接收 SPIKE-K1 串口 CSV；只读串口，不烧录。"""
import argparse, re, sys
from pathlib import Path
import pandas as pd
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
OUT = ROOT / "results/SPIKE_K1_20261108"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--out", default=str(OUT / "cycles.csv"))
    ap.add_argument("--raw", default=str(OUT / "serial_raw.log"))
    a = ap.parse_args()
    import serial
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []; raw = []
    with serial.Serial(a.port, a.baud, timeout=30) as ser:
        while True:
            line = ser.readline().decode("utf-8", "replace").strip()
            if not line: continue
            raw.append(line)
            print(line, flush=True)
            if line.startswith("CYCLE,"):
                p = line.split(",")
                # CYCLE,SRAM,1,0,uniform,K-ANN,1,12345,checksum_acc,checksum_if
                rows.append({"storage": p[1], "T": int(p[2]), "rate_pct": int(p[3]), "pattern": p[4],
                             "kernel": p[5], "rep": int(p[6]), "cycles": int(p[7]),
                             "checksum_acc": float(p[8]), "checksum_if": float(p[9])})
            if line == "SPIKE_K1_END": break
            if line.startswith("ALLOC_FAIL"):
                raise SystemExit(line)
    Path(a.raw).write_text("\n".join(raw) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__": main()